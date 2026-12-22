"""Charts drawn from the recorded measurements in the repository."""
import json, collections as C
from common import *
def calib():
    c = json.loads((REPO/"docs/hybrid/calibration.json").read_text()); h = c["hybrid"]
    qs, ls = [25.1,60.0,100.0,250.0,1000.0,4000.0], [1.0,2.0,3.0,5.0]
    from matplotlib.colors import LinearSegmentedColormap as L
    cm = L.from_list("b", ["#e9f2fd","#9dc8f7","#338ced","#0e3d7e"])
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.15), gridspec_kw={"width_ratios":[1.05,1.25,1.25],"wspace":.3})
    k = c["kalman_process_noise"]; x = [float(a) for a in k]
    ax[0].plot(x,[v[0] for v in k.values()],"-o",color=KAL,ms=4); ax[0].plot(x,[v[1] for v in k.values()],"--o",color=KAL,ms=4,mfc="white")
    ax[0].set_xscale("log"); ax[0].set_ylim(.1,.42); grid(ax[0]); ax[0].axvline(25.1,color=INK,lw=.7,ls=":")
    ax[0].text(28,.395,"chosen 25.1",fontsize=7,color=INK); ax[0].set_xlabel("process noise q"); ax[0].set_ylabel("target RMS (px)")
    ax[0].set_title("(a) Kalman alone"); ax[0].set_xticks([5,25,100,250],["5","25","100","250"]); ax[0].minorticks_off()
    ax[0].lines[0].set_label("whole clip"); ax[0].lines[1].set_label("transitions"); ax[0].legend(loc="upper center",fontsize=6.8,handlelength=2.4,bbox_to_anchor=(.6,.93))
    for i,(a,t) in enumerate(zip(ax[1:],("(b) Hybrid, whole clip","(c) Hybrid, transitions"))):
        M = np.array([[h[f"q={q},p={l}"][i] for q in qs] for l in ls]); a.imshow(M,cmap=cm,vmin=.13,vmax=.38,aspect="auto")
        for r in range(4):
            for s in range(6): a.text(s,r,f"{M[r,s]:.3f}"[1:],ha="center",va="center",fontsize=7,color="white" if M[r,s]>.24 else INK)
        a.add_patch(plt.Rectangle((2.5,1.5),1,1,fill=False,ec=INK,lw=1.6))
        a.set_xticks(range(6),["25","60","100","250","1000","4000"]); a.set_yticks(range(4),["1","2","3","5"]); a.set_xlabel("process noise q of the target"); a.set_title(t)
        a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
        if i==0: a.set_ylabel("proximity weight λ")
    save(fig,"calibration")
def matcher():
    s = rows("docs/matcher-study/stress-pairs.csv"); G = C.defaultdict(list)
    for r in s:
        if r["accepted"]=="True": G[r["clip_id"],r["mode"]].append(float(r["grid_fit_rms_px"]))
    m = {(r["clip_id"],r["mode"]):r for r in rows("docs/matcher-study/measurements.csv")}
    fig, ax = plt.subplots(1,2,figsize=(6.9,2.3),gridspec_kw={"width_ratios":[1.15,1],"wspace":.5}); a=ax[0]
    rng=np.random.default_rng(0); sc=["large-jump","blur","moving-foreground"]
    for i,c in enumerate(sc):
        for d,(mo,co) in zip((-.17,.17),(("lk",HYB),("orb",OTH if 0 else "#8c8c8c"))):
            v=np.array(G[c,mo]); a.scatter(i+d+rng.uniform(-.1,.1,len(v)),v,s=7,color=co,alpha=.55,lw=0)
            a.plot([i+d-.13,i+d+.13],[np.median(v)]*2,color=INK,lw=1.4); a.text(i+d,5,f"n={len(v)}",ha="center",fontsize=6.5,color=MUTED)
    a.set_yscale("log"); a.set_ylim(.008,9); a.set_yticks([.01,.1,1],["0.01","0.1","1"]); a.set_xticks(range(3),["Large jump","Blur","Moving foreground"]); grid(a); a.set_ylabel("motion-fit error (px, log scale)"); a.set_title("(a) Accepted stress pairs, known motion")
    a=ax[1]; real=[c for c in dict.fromkeys(r["clip_id"] for r in m.values()) if m.get((c,"original")) and m[c,"lk"]["background_jitter_px_per_frame2"]]
    f=lambda c,k: float(m[c,k]["background_jitter_px_per_frame2"]); real.sort(key=lambda c:f(c,"orb")/f(c,"lk"))
    for i,c in enumerate(real):
        o=f(c,"original"); a.plot([f(c,"lk")/f(c,"orb"),1],[i,i],color=OTH,lw=1.6,zorder=1); a.scatter(f(c,"lk")/f(c,"orb"),i,color=HYB,s=26,zorder=2); a.scatter(1,i,color="#8c8c8c",s=26,zorder=2)
    a.set_yticks(range(len(real)),[c.replace("real_","").replace("_eval","").replace("_"," ") for c in real]); a.set_xlabel("background jitter relative to ORB (ORB = 1)"); a.set_title("(b) Eight real clips"); grid(a,"x")
    h=[plt.Line2D([],[],marker="o",ls="",color=HYB,ms=5,label="Lucas–Kanade"),plt.Line2D([],[],marker="o",ls="",color="#8c8c8c",ms=5,label="ORB")]
    fig.legend(handles=h,loc="upper center",ncol=2,bbox_to_anchor=(.5,1.06)); save(fig,"matchers"); print(real,[round(f(c,"lk")/f(c,"orb"),2) for c in real])
MO=["stationary","steady_pan","abrupt_pan","gradual_pan","roll_zoom"]; ML=["Stationary","Steady pan","Abrupt pan","Gradual pan","Roll and zoom"]; MK=["o","s","^","D","P"]
def sealed():
    R=rows("docs/zoom-bound/fresh_holdout.csv")+rows("docs/zoom-bound/fresh2_holdout.csv"); D=C.defaultdict(lambda:C.defaultdict(list)); mo={}
    for r in R: D[r["clip_id"],r["window"]=="full"][r["method"]].append(float(r["target_rms_px"])); mo[r["clip_id"]]=r["motion"]
    fig,ax=plt.subplots(1,2,figsize=(6.9,3.1),gridspec_kw={"wspace":.24})
    for a,full,t in zip(ax,(False,True),("(a) Transition windows","(b) Whole clip")):
        lim=(.012,1.6); a.plot(lim,lim,color=MUTED,lw=.8); a.fill_between(lim,lim,[lim[0]]*2,color="#eef5fd",lw=0); w=n=0
        for (c,fl),d in D.items():
            if fl!=full: continue
            x,y=np.mean(d["kalman"]),np.mean(d["kalman_l1"]); w+=y<x; n+=1; i=MO.index(mo[c]); hi=mo[c]=="steady_pan"
            a.scatter(x,y,marker=MK[i],s=24,color=KAL if hi else HYB,edgecolor="white",lw=.5,zorder=3)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim); T=[.02,.05,.1,.2,.5,1]
        a.set_xticks(T,[str(v) for v in T]); a.set_yticks(T,[str(v) for v in T]); a.minorticks_off(); a.set_aspect("equal"); a.grid(color=GRID,lw=.5)
        a.set_xlabel("Kalman error (px)"); a.set_title(t); a.text(1.4,.0145,f"hybrid better: {w} of {n}",ha="right",color=INK,fontsize=7.5); a.text(.0145,1.25,"Kalman better",color=MUTED,fontsize=7.5); print(t,w,n)
    ax[0].set_ylabel("Hybrid error (px)")
    fig.legend(handles=[plt.Line2D([],[],marker=k,ls="",color=KAL if l=="Steady pan" else HYB,ms=5,label=l) for k,l in zip(MK,ML)],loc="upper center",ncol=5,bbox_to_anchor=(.5,1.05),handletextpad=.2,columnspacing=1.4); save(fig,"sealed")
def nus():
    R=rows("docs/zoom-bound/nus/measurements.csv"); J=C.defaultdict(dict); A=C.defaultdict(dict); cat={}; F={}
    for r in R: J[r["clip_id"]][r["method"]]=float(r["whole_frame_jitter_px_per_frame2"]); A[r["clip_id"]][r["method"]]=int(r["attenuated_frames"]); cat[r["clip_id"]]=r["category"]; F[r["clip_id"]]=int(r["frames"])
    cats=["Regular","Zooming","Crowd","Running","Parallax","QuickRotation"]; fig,a=plt.subplots(figsize=(6.9,2.75)); x=0; tick=[]
    for k in cats:
        cs=sorted((c for c in J if cat[c]==k),key=lambda c:J[c]["kalman_l1"]/J[c]["original"]); x0=x
        for c in cs:
            o=J[c]["original"]; h,l=100*J[c]["kalman_l1"]/o,100*J[c]["kalman"]/o
            a.plot([x,x],[h,l],color=OTH,lw=1.6,zorder=1); a.scatter(x,l,color=KAL,s=26,zorder=2,edgecolor="white",lw=.5); a.scatter(x,h,color=HYB,s=26,zorder=3,edgecolor="white",lw=.5); x+=1
        tick.append((x0+x-1)/2); x+=.8
        if k!=cats[-1]: a.axvline(x-.9,color=GRID,lw=.7)
    a.axhline(100,color=INK,lw=.9); a.text(-.6,103,"input",fontsize=7.5,color=INK); a.set_xticks(tick,["Regular","Zooming","Crowd","Running","Parallax","Quick rotation"]); a.tick_params(axis="x",length=0); a.set_xlim(-.8,x-.8); a.set_ylim(0,185); a.set_yticks([0,50,100,150],["0%","50%","100%","150%"]); grid(a); a.set_ylabel("shake left (% of input jitter)")
    a.legend(handles=[plt.Line2D([],[],marker="o",ls="",color=HYB,ms=5,label="Hybrid"),plt.Line2D([],[],marker="o",ls="",color=KAL,ms=5,label="Kalman")],loc="upper left",ncol=2); save(fig,"nus_clips")
    fig,ax=plt.subplots(1,2,figsize=(6.9,2.5),gridspec_kw={"wspace":.34}); a=ax[0]
    ms=["gaussian","fixed","kalman","constant","adaptive_kalman","adaptive","l1_corners","kalman_l1"]
    off={"gaussian":(0,7,"center"),"fixed":(-7,2,"right"),"kalman":(7,-3,"left"),"constant":(-7,0,"right"),"adaptive_kalman":(7,-3,"left"),"adaptive":(-7,-5,"right"),"l1_corners":(7,3,"left"),"kalman_l1":(7,-8,"left")}
    for m in ms:
        X=np.mean([A[c][m] for c in J]); Y=100*np.median([J[c][m]/J[c]["original"] for c in J]); a.scatter(X,Y,s=34,color=COL.get(m,"#a6a6a6"),zorder=3); print(m,round(X,1),round(Y,1))
        dx,dy,ha=off[m]; a.annotate(NAME[m],(X,Y),xytext=(dx,dy),textcoords="offset points",fontsize=7,color=INK,ha=ha)
    a.set_xlim(-6,132); a.set_ylim(40,90); a.set_yticks([40,60,80],["40%","60%","80%"]); grid(a); a.set_xlabel("mean shrunk frames per clip"); a.set_ylabel("median shake left"); a.set_title("(a) Eight methods")
    a=ax[1]; X=[100*A[c]["kalman"]/F[c] for c in J]; Y=[J[c]["kalman_l1"]/J[c]["kalman"] for c in J]
    hard=[cat[c] in("Parallax","QuickRotation") for c in J]
    for f,m,l in((False,"o","other categories"),(True,"X","parallax, quick rotation")): a.scatter([p for p,q in zip(X,hard) if q==f],[p for p,q in zip(Y,hard) if q==f],marker=m,s=28,color=HYB if not f else "#8c8c8c",edgecolor="white",lw=.5,label=l,zorder=3)
    a.axhline(1,color=INK,lw=.9); a.set_ylim(.2,1.5); a.set_xlim(-4,100); grid(a); a.set_xlabel("frames where Kalman was shrunk (% of clip)"); a.set_ylabel("hybrid jitter / Kalman jitter"); a.set_title("(b) 24 clips"); a.legend(loc="upper left",ncol=2,handletextpad=.1,columnspacing=.8); a.set_ylim(.2,1.62)
    save(fig,"nus_mechanism")
for f in(calib,matcher,sealed,nus): f()
