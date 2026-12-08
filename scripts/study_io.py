"""Source identity and safe publication for experiment runners."""
import hashlib
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def safe_case_id(value):
    return bool(re.fullmatch("[A-Za-z0-9_-]+", value))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_revision(root=PROJECT_ROOT):
    root = Path(root)
    marker = root / "SOURCE_REVISION.txt"
    if (root / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    elif marker.is_file():
        revision = marker.read_text().strip()
    else:
        raise ValueError("Run from a Git checkout or the submission archive containing SOURCE_REVISION.txt.")
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError(f"Invalid source revision {revision!r}.")
    return revision


@contextmanager
def study_output(destination, inputs):
    """Publish a whole successful run. Preserve previous runs beside the destination."""
    destination = destination.resolve()
    for source in inputs:
        if Path(source).resolve().is_relative_to(destination):
            raise ValueError(f"Output directory {destination} contains input {source}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-work-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        yield staging
        if not (staging / "run.json").is_file():
            raise ValueError("The benchmark did not produce run.json.")

        lock = destination.parent / f".{destination.name}.publish-lock"
        lock.mkdir()
        previous = None
        try:
            if destination.exists():
                if not destination.is_dir():
                    raise ValueError(f"Expected an output directory at {destination}.")
                if any(destination.iterdir()):
                    if not (destination / "run.json").is_file():
                        raise ValueError(f"Choose a separate output directory. {destination} contains other files.")
                    backup = Path(mkdtemp(prefix=f"{destination.name}-previous-", dir=destination.parent))
                    previous = backup / "results"
                    destination.rename(previous)
                else:
                    destination.rmdir()
            try:
                staging.rename(destination)
            except OSError:
                if previous is not None:
                    previous.rename(destination)
                raise
        finally:
            lock.rmdir()
        if previous is not None:
            print(f"Previous run saved to {previous}.")
        print(f"Completed run saved to {destination}.")
