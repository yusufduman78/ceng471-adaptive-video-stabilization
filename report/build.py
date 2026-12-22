"""Build CENG471-Report.pdf from report.txt, refs.txt and figures/ (HTML printed by headless Chrome)."""
import csv, html, json, re, subprocess, os
from pathlib import Path
H=Path(__file__).resolve().parent; REPO=Path(os.environ["CENG471_REPO"]) if "CENG471_REPO" in os.environ else next(p for p in (H.parent, H.parent.parent/"3-Kod") if (p/"stabilizer").is_dir())
OUT=(REPO.parent/"1-Rapor" if (REPO.parent/"1-Rapor").is_dir() else H)/"CENG471-Report.pdf"
STUDENT=(H/"student-number.txt").read_text().strip() if (H/"student-number.txt").exists() else "STUDENT NUMBER"
FILE={"slices":"time_slices.svg","stages":"stages.svg","ransac":"ransac.svg","filters":"filters.svg","known":"known_paths.svg","samples":"samples.svg","matchers":"matchers.svg","calibration":"calibration.svg","sealed":"sealed.svg","nus_clips":"nus_clips.svg","nus_mechanism":"nus_mechanism.svg","crop":"crop_room.svg","zoom":"zoom_bound.svg"}
src=(H/"report.txt").read_text().replace("{student}",STUDENT); refs=[l.split("|") for l in (H/"refs.txt").read_text().strip().split("\n")]; RK=[r[0] for r in refs]; used=set()
assert len(set(RK))==len(RK)
num={}; nf=nt=ne=0; sec=[0,0]; app=False; toc=[]
for l in src.split("\n"):                                       # pass 1: numbers
    if l.startswith("# "): sec=[sec[0]+1,0]; toc.append((str(sec[0]),l[2:]))
    elif l.startswith("#* "): toc.append(("",l[3:]))
    elif l.startswith("## "):
        sec[1]+=1; m=re.search(r"\{#(\w+)\}",l)
        if m: num["s:"+m[1]]=f"Section {sec[0]}.{sec[1]}"
    m=re.match(r":::(fig|raw|img|table) (\w+)",l)
    if m and m[1]=="table": nt+=m[2]!="revs"; num["t:"+m[2]]="Table B1" if m[2]=="revs" else f"Table {nt}"
    elif m: nf+=1; num["f:"+m[2]]=f"Figure {nf}"
    m=re.search(r"\$\$ \{#(\w+)\}",l)
    if m: ne+=1; num["e:"+m[1]]=f"Eq. ({ne})"
maths=[]
def inline(t):
    hold=[]
    def keep(x): hold.append(x); return f"\x00{len(hold)-1}\x00"
    t=re.sub(r"\$([^$]+)\$",lambda m:(maths.append((m[1],False)),keep(f"\x01{len(maths)-1}\x01"))[1],t)
    t=re.sub(r"`([^`]+)`",lambda m:keep("<code>"+html.escape(m[1]).replace("_","_<wbr>").replace("/","/<wbr>")+"</code>"),t)
    t=html.escape(t,quote=False)
    def cite(m):
        ks=m[1].split(","); used.update(ks); return keep("["+", ".join(f'<a href="#r-{k}">{RK.index(k)+1}</a>' for k in ks)+"]")
    t=re.sub(r"\[@([\w,]+)\]",cite,t)
    t=re.sub(r"\{([fste]:\w+)\}",lambda m:f'<a href="#{m[1].replace(":","-")}">{num[m[1]].replace(" ","&nbsp;")}</a>',t)
    t=re.sub(r"\*\*(.+?)\*\*",r"<b>\1</b>",t); t=re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)",r"<i>\1</i>",t)
    return re.sub(r"\x00(\d+)\x00",lambda m:hold[int(m[1])],t)
def table(key,cap,opt,rs,label=None):
    w=re.search(r"w:([\d,]+)",opt); n=re.search(r"num:(\d)",opt); n=int(n[1]) if n else 99
    o=f'<div class="tab {"small" if "small" in opt else ""} {"split" if "split" in opt else ""} {"tight" if "tight" in opt else ""}" id="t-{key}"><div class="cap"><b>{label or num["t:"+key]}.</b> {inline(cap)}</div><table>'
    if w: o+="<colgroup>"+"".join(f'<col style="width:{x}%">' for x in w[1].split(","))+"</colgroup>"
    for i,r in enumerate(rs):
        c="th" if i==0 else "td"
        if i and all(not x for x in r[1:]): o+=f'<tr class="grp"><td colspan="{len(r)}">{inline(r[0])}</td></tr>'; continue
        o+=("<thead>" if i==0 else "")+"<tr>"+"".join(f'<{c} class="{"n" if j>=n else ""}">{inline(x)}</{c}>' for j,x in enumerate(r))+"</tr>"+("</thead>" if i==0 else "")
    return o+"</table></div>"
PIPE="".join(f'<div class="st"><b>{a}</b><span>{b}</span><code>{c}</code></div>'+(f'<div class="ar"><i>{d}</i><svg viewBox="0 0 30 10"><path d="M0 5H25M20 1l5 4-5 4" fill="none" stroke="#191919" stroke-width="1.2"/></svg></div>' if d else "") for a,b,c,d in [("1 Track","corners, pyramidal Lucas–Kanade, backward check","motion.py","point pairs"),("2 Fit","similarity with RANSAC, reject weak fits","motion.py","T<sub>t</sub>"),("3 Chain","camera path from frame 0","trajectory.py","P<sub>t</sub>"),("4 Smooth","Kalman target, then L1 with crop rule","l1_path.py","S<sub>t</sub>"),("5 Render","exact crop check, one Lanczos warp","render.py",None)])
def nus_table():
    J={}; cats=[]
    for r in csv.DictReader((REPO/"docs/zoom-bound/nus/measurements.csv").open()): J.setdefault(r["clip_id"],{"f":r["frames"]})[r["method"]]=(float(r["whole_frame_jitter_px_per_frame2"]),r["attenuated_frames"])
    rs=[["Clip","Frames","Input jitter","Gaussian","Kalman","Adaptive Kalman","Corner L1","Hybrid","Shrunk, Kalman","Shrunk, hybrid"]]
    N={"quickrotation":"Quick rotation"}
    for c,d in J.items():
        o=d["original"][0]; p=lambda m:f"{100*d[m][0]/o:.0f}%"; k,h=p("kalman"),p("kalman_l1")
        if d["kalman"][0]<d["kalman_l1"][0]: k=f"**{k}**"
        else: h=f"**{h}**"
        a,b=c[4:].rsplit("_",1); rs.append([f"{N.get(a,a.capitalize())} {b}",d["f"],f"{o:.2f}",p("gaussian"),k,p("adaptive_kalman"),p("l1_corners"),h,d["kalman"][1],d["kalman_l1"][1]])
    return rs,"small tight num:1 w:17,8,9,10,9,11,9,9,9,9"
def real_table():
    J={}
    for r in csv.DictReader((REPO/"docs/zoom-bound/real/measurements.csv").open()): J.setdefault((r["clip_id"],r["scenario"],r["frames"]),{})[r["method"]]=float(r["background_jitter_px_per_frame2"])
    M=["original","gaussian","kalman","adaptive_kalman","l1_corners","kalman_l1"]; rs=[["Clip","Scenario","Frames","Input","Gaussian","Kalman","Adaptive Kalman","Corner L1","Hybrid"]]
    for (c,s,f),d in J.items():
        lo=min(round(d[m],3) for m in M); rs.append([c.replace("real_","").replace("_eval","").replace("_"," "),s.replace("_"," "),f]+[f"**{d[m]:.3f}**" if round(d[m],3)==lo else f"{d[m]:.3f}" for m in M])
    return rs,"small num:2 w:17,18,8,9,10,9,11,9,9"
out=[]; L=src.split("\n"); i=0; sec=[0,0]; ne=0
while i<len(L):
    l=L[i]
    if not l.strip(): i+=1; continue
    m=re.match(r":::(\w+) ?(.*)",l)
    if l.startswith("# "): sec=[sec[0]+1,0]; out.append(f'<h1 id="h{sec[0]}"><span>{sec[0]}</span>{inline(l[2:])}</h1>')
    elif l.startswith("#* "): out.append(f'<h1 class="un" id="h-{l[3:].split()[-1] if "Appendix" not in l else l[12]}">{inline(l[3:])}</h1>')
    elif l.startswith("## "):
        sec[1]+=1; k=re.search(r" ?\{#(\w+)\}",l); t=re.sub(r" ?\{#\w+\}","",l[3:]); out.append(f'<h2 id="{"s-"+k[1] if k else ""}"><span>{sec[0]}.{sec[1]}</span>{inline(t)}</h2>')
    elif m and m[1]=="fig":
        head,cap=m[2].split(" | ",1); k,w=head.split(); out.append(f'<figure id="f-{k}"><img src="figures/{FILE[k]}" style="width:{w}%"><figcaption><b>{num["f:"+k]}.</b> {inline(cap)}</figcaption></figure>')
    elif m and m[1]=="img":
        head,cap=m[2].split(" | ",1); k,f,w=head.split(); out.append(f'<figure id="f-{k}"><img src="figures/{f}" style="width:{w}%"><figcaption><b>{num["f:"+k]}.</b> {inline(cap)}</figcaption></figure>')
    elif m and m[1]=="raw":
        k,cap=m[2].split(" | ",1); out.append(f'<figure id="f-{k}"><div class="pipe">{PIPE}</div><figcaption><b>{num["f:"+k]}.</b> {inline(cap)}</figcaption></figure>')
    elif m and m[1]=="table":
        k,cap,*opt=m[2].split(" | "); rs=[]
        while i+1<len(L) and L[i+1].startswith("|"): i+=1; rs.append([c.strip() for c in L[i].strip()[1:-1].split("|")])
        assert len({len(r) for r in rs})==1,(k,[len(r) for r in rs]); out.append(table(k,cap,opt[0] if opt else "",rs))
    elif m and m[1]=="csv":
        k,cap=m[2].split(" | ",1); rs,o=nus_table() if k=="nus" else real_table(); out.append(table("app-"+k,cap,o,rs,"Table A1" if k=="nus" else "Table B1"))
    elif m and m[1]=="refs": out.append('<ol class="refs">'+"".join(f'<li id="r-{k}">{html.escape(t)}{f""" <a href="{html.escape(u)}">{html.escape(re.sub("^https?://(www.)?","",u) if len(u)<70 else re.sub("^https?://(www.)?","",u).split("/")[0])}</a>""" if u else ""}</li>' for k,t,u in refs)+"</ol>")
    elif m and m[1]=="algo":
        b=[]; 
        while i+1<len(L) and L[i+1].strip(): i+=1; b.append(L[i])
        o=f'<div class="algo"><div class="at"><b>Algorithm 1.</b> {inline(m[2])}</div>'; ol=False
        for x in b:
            q=re.match(r"\d+\. (.*)",x)
            if q and not ol: o+="<ol>"; ol=True
            if not q and ol: o+="</ol>"; ol=False
            o+=f"<li>{inline(q[1])}</li>" if q else f"<p>{inline(x)}</p>"
        out.append(o+"</div>")
    elif l.startswith("```"):
        b=[]; i+=1
        while not L[i].startswith("```"): b.append(L[i]); i+=1
        out.append("<pre>"+html.escape("\n".join(b))+"</pre>")
    elif l.startswith("$$"):
        k=re.search(r"\{#(\w+)\}",l); t=re.match(r"\$\$(.*)\$\$",l)[1]; maths.append((t,True)); no=""
        if k: ne+=1; no=f"<span>({ne})</span>"
        out.append(f'<div class="eq" id="e-{k[1] if k else ""}">\x01{len(maths)-1}\x01{no}</div>')
    elif l.startswith("- "):
        b=[l]
        while i+1<len(L) and L[i+1].startswith("- "): i+=1; b.append(L[i])
        out.append("<ul>"+"".join(f"<li>{inline(x[2:])}</li>" for x in b)+"</ul>")
    else: out.append(f"<p>{inline(l)}</p>")
    i+=1
body="\n".join(out)
abstract="""Handheld video mixes deliberate camera motion with shake. This project builds an offline stabilizer from classical image processing that reduces the shake, keeps deliberate starts and stops, and never cuts away more than 10% of the picture. Corners are tracked with pyramidal Lucas–Kanade optical flow, and a similarity transform is fitted to each frame pair with RANSAC. The resulting camera path is smoothed in two stages. A light Kalman smoother proposes a target, and an L1-optimal linear program finds a simple path close to it, under the constraints that the crop window stays inside every frame and that the correction zooms by at most 2%.
The smoother settings were chosen on 19 development clips and frozen before testing. On two sealed batches of 20 synthetic clips with known motion, the error at motion transitions was 32% and 35% lower than with a Kalman smoother alone, while the error over whole clips was about equal. On 24 clips of the NUS benchmark, the median remaining jitter was 47% of the input, against 79% for Kalman at the same cropping score, because Kalman's corrections had to be weakened on about 96 frames per clip and the proposed method's on about one. The method is weaker on long steady pans, and it does not help on quick rotations or scenes with strong depth. A comparison with published outputs of the neural method FuSta shows that the latter removes more shake and keeps the full frame, while the proposed method preserves shape better and runs on a laptop CPU."""
maths_out=json.loads(subprocess.run(["node","-e","const k=require('./assets/katex/katex.min.js');const m=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(m.map(([t,d])=>k.renderToString(t,{displayMode:d,throwOnError:true,strict:false}))))"],input=json.dumps(maths),capture_output=True,text=True,cwd=H,check=True).stdout)
body=re.sub("\x01(\\d+)\x01",lambda m:maths_out[int(m[1])],body)
missing=[k for k in RK if k not in used]; print("uncited:",missing)
unref=[k for k in num if k[0] in "ft" and "{"+k+"}" not in src]; print("figures/tables never mentioned:",unref)
PG=json.loads((H/"pages.json").read_text()) if (H/"pages.json").exists() else {}
tocs="".join(f'<div><span>{n}</span><a href="#{("h"+n) if n else ("h-References" if t=="References" else "h-"+t[9])}">{html.escape(t)}</a><i></i><em>{PG.get(t,"")}</em></div>' for n,t in toc)
page=f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Adaptive Video Stabilization Using Image Processing Techniques</title><meta name="author" content="Yusuf Duman"><link rel="stylesheet" href="assets/katex/katex.min.css"><link rel="stylesheet" href="style.css"></head><body>
<section class="cover"><div class="c1">CENG471 – Introduction to Image Processing<br>2026–2027 Fall Semester · Term Project Report</div><h1>Adaptive Video Stabilization Using Image Processing Techniques</h1><p class="sub">A Kalman target and an L1-optimal camera path that plans its own crop</p><img src="figures/cover.png"><p class="cc">One image column of a shaky street clip over 300 frames. Top: input. Bottom: stabilized.</p><table><tr><td>Student</td><td>Yusuf Duman</td></tr><tr><td>Student number</td><td>{STUDENT}</td></tr><tr><td>Project</td><td>ID22, individual project</td></tr><tr><td>Source code</td><td><a href="https://github.com/yusufduman78/ceng471-adaptive-video-stabilization">github.com/yusufduman78/ceng471-adaptive-video-stabilization</a>, revision edebfa2</td></tr></table></section>
<section class="abs"><h1 class="un">Abstract</h1>{"".join(f"<p>{html.escape(p)}</p>" for p in abstract.split(chr(10)))}<p class="kw"><b>Keywords:</b> video stabilization, optical flow, RANSAC, Kalman smoothing, L1 optimization, crop constraint, NUS benchmark</p><h1 class="un">Contents</h1><div class="toc">{tocs}</div></section>
{body}</body></html>"""
(H/"report.html").write_text(page)
subprocess.run([os.environ.get("CHROME","/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),"--headless=new","--disable-gpu","--no-pdf-header-footer","--allow-file-access-from-files",f"--print-to-pdf={OUT}",f"file://{H}/report.html"],capture_output=True,timeout=100)

txt=[re.sub(r"\s+"," ",t) for t in subprocess.run(["pdftotext","-layout",str(OUT),"-"],capture_output=True,text=True).stdout.split("\f")]
new={t:next(i+1 for i,x in enumerate(txt) if i>1 and re.search(rf"(^|\s){n}\s{re.escape(t)}\s" if n else rf"(^|\s){re.escape(t)}\s",x) and (n or t=="References" or re.search(rf"{re.escape(t)} Table",x))) for n,t in toc}
if new!=PG: (H/"pages.json").write_text(json.dumps(new)); print("page numbers changed, run again")
else: print("page numbers stable")
print(new, len(txt)-1,"pages")
