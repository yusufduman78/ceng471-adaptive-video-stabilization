"""Local demo server: upload a video, pick a smoother, watch the stabilized result.

    python -m webapp.server            # then open http://127.0.0.1:8472

Standard library only (plus the project's own dependencies and ffmpeg).
Uploads and results are kept under outputs/webapp/ and survive a restart.
The server listens on 127.0.0.1 only.
"""
import argparse
import json
import mimetypes
import re
import shutil
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from webapp import pipeline
from stabilizer.methods import DEFAULT_METHOD, METHODS

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
STORE = ROOT / "outputs" / "webapp"
MAX_UPLOAD_BYTES = 600 * 1024 * 1024
ID = re.compile(r"^[0-9a-f]{12}$")
SAMPLES = {
    "nus_crowd_1": ("NUS food court", "NUS benchmark: crowd, strong shake", "outputs/nus-clips/nus_crowd_1.mp4"),
    "nus_regular_0": ("NUS building", "NUS benchmark: handheld walk past a building", "outputs/nus-clips/nus_regular_0.mp4"),
    "nus_regular_1": ("NUS street", "NUS benchmark: handheld walk along a street", "outputs/nus-clips/nus_regular_1.mp4"),
    "nus_zooming_0": ("NUS zoom", "NUS benchmark: shaky zooming", "outputs/nus-clips/nus_zooming_0.mp4"),
    "nus_running_0": ("NUS running", "NUS benchmark: running, strong shake", "outputs/nus-clips/nus_running_0.mp4"),
    "nus_regular_2": ("NUS walk", "NUS benchmark: regular handheld walk", "outputs/nus-clips/nus_regular_2.mp4"),
    "walk_street": ("Street walk", "Handheld walk with a passing van", "outputs/followup-clips/walk_street.mp4"),
    "stress_coastal_run": ("Coastal run", "Running with fast shake", "outputs/followup-clips/stress_coastal_run.mp4"),
    "real_walking_eval": ("Night walk", "Walking past lights at night", "outputs/clips/real_walking_eval.mp4"),
    "pan_colonnade": ("Colonnade pan", "Night rotation past columns", "outputs/followup-clips/pan_colonnade.mp4"),
    "parallax_facade": ("Facade parallax", "Near and far objects move differently", "outputs/followup-clips/parallax_facade.mp4"),
    "syn_pan_start_stop_eval": ("Synthetic start-stop pan", "Procedural scene with known shake",
                                "outputs/clips/syn_pan_start_stop_eval.mp4"),
}

jobs = {}
lock = threading.Lock()
worker = ThreadPoolExecutor(max_workers=2)


def update(key, **values):
    with lock:
        jobs.setdefault(key, {}).update(values)


def status(key):
    with lock:
        return dict(jobs.get(key, {}))


def upload_dir(upload_id):
    return STORE / "uploads" / upload_id


def run_dir(upload_id, run_id):
    return upload_dir(upload_id) / "runs" / run_id


def upload_status(upload_id):
    state = status(upload_id)
    meta = upload_dir(upload_id) / "meta.json"
    if not state and meta.exists():
        state = {"state": "ready", "stage": "track", "progress": 1.0}
    if state.get("state") == "ready" and meta.exists():
        state["meta"] = json.loads(meta.read_text())
        state["original"] = f"/files/{upload_id}/original.mp4"
        runs = sorted((upload_dir(upload_id) / "runs").glob("*/result.json"), key=lambda p: p.stat().st_mtime)
        state["runs"] = [p.parent.name for p in runs]
    return state


def run_status(upload_id, run_id):
    state = status(run_id)
    result = run_dir(upload_id, run_id) / "result.json"
    if not state and result.exists():
        state = {"state": "done", "stage": "render", "progress": 1.0}
    if state.get("state") == "done" and result.exists():
        state["result"] = json.loads(result.read_text())
        base = f"/files/{upload_id}/runs/{run_id}"
        state["files"] = {"stabilized": f"{base}/stabilized.mp4", "side_by_side": f"{base}/side_by_side.mp4"}
    return state


def start_upload(source, upload_id, cleanup):
    def job():
        try:
            update(upload_id, state="processing")
            pipeline.prepare(source, upload_dir(upload_id),
                             lambda stage, progress: update(upload_id, stage=stage, progress=round(progress, 3)))
            update(upload_id, state="ready", stage="track", progress=1.0)
        except Exception as error:  # reported to the page
            traceback.print_exc()
            update(upload_id, state="error", error=str(error) or type(error).__name__)
        finally:
            if cleanup:
                Path(source).unlink(missing_ok=True)
    update(upload_id, state="queued", stage="prepare", progress=0.0)
    worker.submit(job)


def start_run(upload_id, method, minimum_area):
    run_id = uuid.uuid4().hex[:12]
    target = run_dir(upload_id, run_id)
    target.mkdir(parents=True)

    def job():
        try:
            update(run_id, state="processing")
            pipeline.run(upload_dir(upload_id), target, method, minimum_area,
                         lambda stage, progress: update(run_id, stage=stage, progress=round(progress, 3)))
            update(run_id, state="done", stage="render", progress=1.0)
        except Exception as error:
            traceback.print_exc()
            update(run_id, state="error", error=str(error) or type(error).__name__)
    update(run_id, state="queued", stage="smooth", progress=0.0)
    worker.submit(job)
    return run_id


class Handler(BaseHTTPRequestHandler):
    server_version = "StabilizerDemo/1.0"

    def log_message(self, format, *args):
        if not self.path.startswith(("/api/uploads/", "/api/runs/")):
            super().log_message(format, *args)

    # -- helpers -----------------------------------------------------------
    def send_json(self, payload, code=HTTPStatus.OK):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, message):
        self.send_json({"error": message}, code)

    def send_file(self, path):
        if not path.is_file():
            return self.fail(HTTPStatus.NOT_FOUND, "Not found.")
        size = path.stat().st_size
        start, end = 0, size - 1
        match = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
            else:
                start = max(0, size - int(match.group(2)))
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if path.suffix == ".mp4" and "download" in self.path:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = stream.read(min(1 << 20, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    # -- routes ------------------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        if not parts:
            return self.send_file(STATIC / "index.html")
        if parts[0] == "static" and len(parts) == 2 and (STATIC / parts[1]).is_file():
            return self.send_file(STATIC / parts[1])
        if parts == ["api", "methods"]:
            return self.send_json({"default": DEFAULT_METHOD, "methods": [
                {"key": key, "label": value["label"], "summary": value["summary"]} for key, value in METHODS.items()]})
        if parts == ["api", "samples"]:
            return self.send_json({"samples": [
                {"key": key, "label": label, "summary": summary}
                for key, (label, summary, path) in SAMPLES.items() if (ROOT / path).is_file()]})
        if len(parts) == 3 and parts[:2] == ["api", "uploads"] and ID.match(parts[2]):
            return self.send_json(upload_status(parts[2]))
        if len(parts) == 4 and parts[:2] == ["api", "runs"] and ID.match(parts[2]) and ID.match(parts[3]):
            return self.send_json(run_status(parts[2], parts[3]))
        if parts[0] == "files" and len(parts) >= 3 and ID.match(parts[1]):
            if len(parts) == 3 and parts[2] == "original.mp4":
                return self.send_file(upload_dir(parts[1]) / "original.mp4")
            if (len(parts) == 5 and parts[2] == "runs" and ID.match(parts[3])
                    and parts[4] in ("stabilized.mp4", "side_by_side.mp4")):
                return self.send_file(run_dir(parts[1], parts[3]) / parts[4])
        self.fail(HTTPStatus.NOT_FOUND, "Not found.")

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/api/uploads":
            upload_id = uuid.uuid4().hex[:12]
            target = upload_dir(upload_id)
            if "sample" in query:
                sample = SAMPLES.get(query["sample"][0])
                if sample is None or not (ROOT / sample[2]).is_file():
                    return self.fail(HTTPStatus.BAD_REQUEST, "Unknown sample.")
                target.mkdir(parents=True)
                start_upload(ROOT / sample[2], upload_id, cleanup=False)
                return self.send_json({"upload_id": upload_id})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_UPLOAD_BYTES:
                return self.fail(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Send a video of at most 600 MB.")
            target.mkdir(parents=True)
            suffix = Path(self.headers.get("X-Filename", "upload.mp4")).suffix.lower()
            source = target / f"source{suffix if re.match(r'^[.][a-z0-9]{1,5}$', suffix) else '.bin'}"
            with source.open("wb") as stream:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    stream.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                shutil.rmtree(target, ignore_errors=True)
                return self.fail(HTTPStatus.BAD_REQUEST, "The upload was interrupted.")
            start_upload(source, upload_id, cleanup=True)
            return self.send_json({"upload_id": upload_id})
        if url.path == "/api/runs":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                upload_id, method = body["upload_id"], body.get("method", DEFAULT_METHOD)
                minimum_area = float(body.get("minimum_area", 0.90))
            except (ValueError, KeyError, TypeError):
                return self.fail(HTTPStatus.BAD_REQUEST, "Send upload_id, method, and minimum_area.")
            if not ID.match(str(upload_id)) or method not in METHODS or not 0.5 <= minimum_area <= 1.0:
                return self.fail(HTTPStatus.BAD_REQUEST, "Unknown upload or method, or crop out of range.")
            if upload_status(upload_id).get("state") != "ready":
                return self.fail(HTTPStatus.CONFLICT, "The video is not ready yet.")
            return self.send_json({"run_id": start_run(upload_id, method, minimum_area)})
        self.fail(HTTPStatus.NOT_FOUND, "Not found.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8472)
    args = parser.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Stabilization demo on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
