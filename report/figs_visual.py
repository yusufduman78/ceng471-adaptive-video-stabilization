"""Figures computed from the video clips with the frozen settings (illustrations and intermediate stages)."""
import sys
from common import *
from stabilizer.methods import smooth_path, SETTINGS
from stabilizer.motion import track_correspondences
from stabilizer.render import constrain_corrections, warp_and_crop, _center_crop
from stabilizer.trajectory import correction_matrices, compose_path, path_parameters
from stabilizer.l1_path import center_parameters, smooth_kalman_l1
cv2.setNumThreads(2)
def run(fr, fps, methods=("kalman","kalman_l1")):
    h,w=fr[0].shape[:2]; P,ok=path_of(fr); out={}
    for m in methods:
        S=smooth_path(m,P,ok,fps,(w,h)); C=correction_matrices(P,S); ap,crop,st=constrain_corrections(C,w,h,.9); out[m]=(S,C,ap,crop,st)
    return P,ok,out
def border(ax,c):
    for s in ax.spines.values(): s.set_visible(True); s.set_color(c); s.set_linewidth(1.6)
def slices():
    fr=frames(clip("nus_regular_1")); P,ok,o=run(fr,29); h,w=fr[0].shape[:2]; col=345; N=len(fr)
    V={"Input":fr,"Kalman":[warp_and_crop(f,c,o["kalman"][3]) for f,c in zip(fr,o["kalman"][2])],"Hybrid":[warp_and_crop(f,c,o["kalman_l1"][3]) for f,c in zip(fr,o["kalman_l1"][2])]}
    fig=plt.figure(figsize=(6.9,3.35)); g=fig.add_gridspec(3,2,width_ratios=[1.05,1.6],wspace=.05,hspace=.12)
    a=fig.add_subplot(g[:,0]); show(a,rgb(fr[100])); a.axvline(col,color="white",lw=2.4); a.axvline(col,color=HYB,lw=1.2); a.set_title("Sampled column, frame 100",fontsize=8)
    for i,(k,v) in enumerate(V.items()):
        a=fig.add_subplot(g[i,1]); s=np.stack([rgb(f)[40:320,col] for f in v],1); a.imshow(s,aspect="auto",interpolation="nearest"); a.set_yticks([]); a.set_xticks([]); a.spines[:].set_visible(False)
        a.text(.008,.94,k,transform=a.transAxes,va="top",fontsize=8,fontweight="bold",color="white",bbox=dict(fc=INK,ec="none",pad=2.2,alpha=.85))
    a.set_xticks([0,60,120,180,240,299],["0","60","120","180","240","299"]); a.set_xlabel("frame"); save(fig,"time_slices")
def stages():
    fr=frames(clip("nus_crowd_1")); P,ok,o=run(fr,30); cc=np.array([319.5,179.5,1]); t=60+int(np.linalg.norm((o["kalman_l1"][1][60:240]@cc)[:,:2]-cc[:2],axis=1).argmax()); g0,g1=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in fr[t:t+2]]; S,C,ap,crop,st=o["kalman_l1"]
    fig,ax=plt.subplots(2,3,figsize=(6.9,2.95),gridspec_kw={"wspace":.05,"hspace":.24})
    show(ax[0,0],rgb(fr[t])); ax[0,0].set_title("(a) Input frame")
    c=cv2.goodFeaturesToTrack(g0,350,.01,8)[:,0]; e=cv2.cornerMinEigenVal(g0,3); a=ax[0,1]; show(a,np.log10(e+1e-6)); a.images[0].set_cmap("gray"); a.scatter(*c.T,s=5,color=HYB,lw=0); a.set_xlim(-.5,639.5); a.set_ylim(359.5,-.5); a.set_title(f"(b) {len(c)} corners")
    p,q=track_correspondences(g0,g1); A,inl=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.5); i=inl.ravel()==1; d=q-p; a=ax[0,2]; show(a,cv2.cvtColor(g0,cv2.COLOR_GRAY2RGB)//2+110)
    for m,cc in((i,HYB),(~i,KAL)): a.quiver(*p[m].T,*(d[m]*6).T,color=cc,angles="xy",scale_units="xy",scale=1,width=.004,headwidth=4)
    a.set_xlim(-.5,639.5); a.set_ylim(359.5,-.5); a.set_title(f"(c) {i.sum()} agree, {(~i).sum()} rejected"); print("tracks",len(p),i.sum())
    a=ax[1,0]; pp=center_parameters(P,(640,360)); ss=center_parameters(S,(640,360)); a.plot(pp[:,1],color=INP,lw=1,label="measured P"); a.plot(ss[:,1],color=HYB,label="smoothed S"); a.axvline(t,color=INK,lw=.7,ls=":"); a.set_title("(d) Vertical camera path (px)"); a.legend(loc="best",fontsize=6.5); a.set_xticks([0,100,200]); a.tick_params(pad=1); grid(a)
    a=ax[1,1]; W=cv2.warpAffine(fr[t],C[t][:2],(640,360),flags=cv2.INTER_LANCZOS4,borderValue=(255,255,255)); show(a,rgb(W)); l,tp,r,b=crop; a.add_patch(plt.Rectangle((l,tp),r-l,b-tp,fill=False,ec=HYB,lw=1.4)); a.set_title("(e) Corrected and window")
    show(ax[1,2],rgb(warp_and_crop(fr[t],ap[t],crop))); ax[1,2].set_title("(f) Output frame"); save(fig,"stages")
def ransac():
    fr=frames(clip("walk_street")); best=None
    for t in (75,):
        g=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in fr[t:t+2]]; m=track_correspondences(*g)
        if m is None: continue
        p,q=m; cv2.setRNGSeed(471); A,inl=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.5); i=inl.ravel()==1
        if best is None or (~i).sum()>best[0]: best=((~i).sum(),t,p,q,A,i)
    _,t,p,q,A,i=best; fig,ax=plt.subplots(1,2,figsize=(6.9,2.35),gridspec_kw={"width_ratios":[1.72,1],"wspace":.2}); a=ax[0]; g=cv2.cvtColor(fr[t],cv2.COLOR_BGR2GRAY); show(a,cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)//2+110); d=q-p
    for m,c in((i,HYB),(~i,KAL)): a.quiver(*p[m].T,*(d[m]*4).T,color=c,angles="xy",scale_units="xy",scale=1,width=.0032,headwidth=4)
    a.set_xlim(-.5,639.5); a.set_ylim(359.5,-.5); a.set_title(f"(a) Tracked motion, drawn 4× longer")
    a=ax[1]; e=q-(p@A[:,:2].T+A[:,2]); th=np.linspace(0,2*np.pi,100); a.fill(2.5*np.cos(th),2.5*np.sin(th),color="#eef5fd"); a.plot(2.5*np.cos(th),2.5*np.sin(th),color=INK,lw=.8)
    a.scatter(*e[~i].T,s=9,color=KAL,lw=0,label=f"rejected ({(~i).sum()})"); a.scatter(*e[i].T,s=7,color=HYB,lw=0,alpha=.6,label=f"agree ({i.sum()})"); a.set_aspect("equal"); a.axhline(0,color=GRID,lw=.6,zorder=0); a.axvline(0,color=GRID,lw=.6,zorder=0); a.set_xlabel("residual x (px)"); a.set_ylabel("residual y (px)",labelpad=0); a.set_title("(b) Residual to the fitted motion"); a.set_xlim(-6,6); a.set_ylim(-6,6); a.legend(loc="lower right",handletextpad=.1); save(fig,"ransac"); print("outside view",(np.abs(e)>6).any(1).sum()); print(t,len(p),i.sum())
def response():
    from stabilizer.classic_smoothers import gaussian_smooth_values,kalman_smooth_values
    from stabilizer.trajectory import _centered_mean
    n=961; x=np.zeros((n,1)); x[n//2]=1; fps=24; F=np.fft.rfftfreq(n,1/fps)
    K={"Moving average ±0.25 s":(_centered_mean(x,6),"#8c8c8c","--"),"Gaussian σ = 5.5 frames":(gaussian_smooth_values(x,5.5),L1,"-"),"Kalman q = 25.1":(kalman_smooth_values(x,25.1,1/fps),KAL,"-"),"Kalman q = 250 (hybrid target)":(kalman_smooth_values(x,250.,1/fps),HYB,"-")}
    fig,ax=plt.subplots(1,2,figsize=(6.9,2.15),gridspec_kw={"wspace":.24})
    for k,(v,c,ls) in K.items():
        ax[0].plot(np.arange(n)-n//2,v[:,0],color=c,ls=ls,label=k); H=np.abs(np.fft.rfft(v[:,0])); ax[1].plot(F,H,color=c,ls=ls); print(k,"gain at 1.8Hz %.3f 1Hz %.3f 3Hz %.3f"%tuple(np.interp([1.8,1,3],F,H)))
    ax[0].set_xlim(-20,20); ax[0].set_xlabel("frame offset"); ax[0].set_title("(a) Weight given to neighbouring frames"); ax[1].set_xlim(0,6); ax[1].set_ylim(0,1.03); ax[1].set_xlabel("frequency (Hz) at 24 fps"); ax[1].set_title("(b) Share of the motion that passes"); [grid(a) for a in ax]
    fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",ncol=4,bbox_to_anchor=(.5,1.1),columnspacing=1.2,handlelength=1.6); save(fig,"filters")
def crop_room():
    fr=frames(clip("nus_regular_0")); P,ok,o=run(fr,29); w,h=640,360; l,t,r,b=_center_crop(w,h,np.sqrt(.9)); c=np.array([[l,r-1,r-1,l],[t,t,b-1,b-1],[1,1,1,1.]])
    fig=plt.figure(figsize=(6.9,3.6)); g=fig.add_gridspec(2,2,height_ratios=[1.15,1],hspace=.32,wspace=.06); room={}
    for m in("kalman","kalman_l1"):
        s=(np.linalg.inv(o[m][1])@c)[:,:2]; room[m]=np.minimum(s,np.array([[w-1],[h-1]])-s).min((1,2)); print(m,"shrunk",(o[m][4]<1).sum(),"min room",room[m].min().round(2))
    k=int(room["kalman"].argmin())
    for j,m in enumerate(("kalman","kalman_l1")):
        a=fig.add_subplot(g[0,j]); pad=30; T=np.array([[1,0,pad],[0,1,pad]],float); W=cv2.warpAffine(fr[k],(np.vstack([T,[0,0,1]])@o[m][1][k])[:2],(w+2*pad,h+2*pad),borderValue=(255,255,255)); show(a,rgb(W)); bad=room[m][k]<0; a.add_patch(plt.Rectangle((l+pad,t+pad),r-l,b-t,fill=False,ec=COL[m],lw=1.8)); q=(o[m][1][k]@np.array([[0,w,w,0],[0,0,h,h],[1,1,1,1.]]))[:2]+pad; a.add_patch(plt.Polygon(q.T,fill=False,ec=INK,lw=.7)); a.set_title(f"({'ab'[j]}) {NAME[m]}, frame {k}: "+(f"{-room[m][k]:.1f} px short" if bad else f"fits, {room[m][k]:.1f} px spare"),fontsize=7.8)
    a=fig.add_subplot(g[1,:]); a.axhspan(-40,0,color="#f4f4f4"); a.axhline(0,color=INK,lw=.9)
    for m in room: a.plot(room[m],color=COL[m],label=f"{NAME[m]}: {(o[m][4]<1).sum()} of {len(fr)} frames shrunk",lw=1.2)
    a.set_ylim(min(room["kalman"].min()*1.08,-1),20); a.set_xlim(0,len(fr)); grid(a); a.set_xlabel("frame"); a.set_ylabel("spare room (px)"); a.set_title("(c) Smallest distance from a window corner to the frame edge, before any shrinking"); a.legend(loc="upper center",ncol=2,bbox_to_anchor=(.5,1.02)); a.text(3,-3.5,"does not fit",fontsize=7,color=MUTED); save(fig,"crop_room")
def zoom():
    fr=frames(clip("nus_running_3")); P,ok=path_of(fr); w,h=640,360; fig,ax=plt.subplots(1,2,figsize=(6.9,1.95),gridspec_kw={"wspace":.24})
    from stabilizer.methods import SETTINGS as s
    for mz,c,l in((None,KAL,"corner rule only"),(.02,HYB,"with ±2% zoom bound")):
        S=smooth_kalman_l1(P,(w,h),30.,s["hybrid_process_noise"],s["hybrid_proximity"],max_zoom=mz); C=correction_matrices(P,S); z=100*(np.hypot(C[:,0,0],C[:,1,0])-1); ctr=np.array([(w-1)/2,(h-1)/2,1]); sh=np.linalg.norm((C@ctr)[:,:2]-ctr[:2],axis=1); ax[0].plot(z,color=c,label=l); ax[1].plot(sh,color=c); print(l,"zoom %.1f..%.1f shift max %.1f"%(z.min(),z.max(),sh.max()))
    ax[0].axhspan(-2,2,color="#eef5fd",zorder=0); ax[0].set_title("(a) Zoom of the correction (%)"); ax[1].set_title("(b) Shift of the frame centre (px)"); [ (grid(a),a.set_xlabel("frame"),a.set_xlim(0,len(fr))) for a in ax]; fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",ncol=2,bbox_to_anchor=(.5,1.12)); save(fig,"zoom_bound")
def samples():
    from generate_fixture import render_trajectory
    syn=render_trajectory(2802,np.eye(3)[None])[0]; syn=cv2.resize(syn,(480,360),interpolation=cv2.INTER_NEAREST)[45:315]; syn=cv2.resize(syn,(640,360))
    L=[("Synthetic scene",syn),("NUS Regular","nus_regular_1"),("NUS Zooming","nus_zooming_0"),("NUS Crowd","nus_crowd_1"),("NUS Running","nus_running_0"),("Street walk","walk_street"),("Night run, blur","real_blur_eval"),("Train, moving foreground","real_foreground_eval"),("Near and far parallax","real_parallax_eval")]
    fig,ax=plt.subplots(3,3,figsize=(6.9,4.35),gridspec_kw={"wspace":.04,"hspace":.16})
    for i,(a,(n,v)) in enumerate(zip(ax.flat,L)): show(a,rgb(v if not isinstance(v,str) else frames(clip(v),91)[90])); a.set_title(f"({'abcdefghi'[i]}) {n}",fontsize=7.8)
    save(fig,"samples")
def known():
    import tempfile; from pathlib import Path as Q
    from scripts.compare_smoothing import write_pair; from stabilizer.smoothing_study import load_cases,motion_paths
    from scripts.compare_fresh_holdout import paths_for,frozen_settings
    cs={c["clip_id"]:c for c in load_cases(REPO/"data/fresh2_cases.csv")}; fig,ax=plt.subplots(2,2,figsize=(6.9,3.5),gridspec_kw={"wspace":.18,"hspace":.36})
    for j,(cid,t) in enumerate((("fresh2_02_abrupt_pan","abrupt pan"),("fresh2_01_steady_pan","steady pan"))):
        c=cs[cid]; T,No,win=motion_paths(c)
        with tempfile.TemporaryDirectory() as d: E,rej=write_pair(Q(d)/cid,c,T,No)["noisy"]
        p=paths_for(E,rej,frozen_settings()); f=lambda M:center_parameters(M,(320,240))[:,0]; a=ax[0,j]
        a.plot(f(No),color=OTH,lw=1,label="measured"); a.plot(f(T),color=INK,lw=1,ls="--",label="intended"); a.plot(f(p["kalman"]),color=KAL,label="Kalman"); a.plot(f(p["kalman_l1"]),color=HYB,label="Hybrid"); a.set_title(f"({'ab'[j]}) Horizontal path, {t} (px)"); grid(a)
        b=ax[1,j]; b.plot(np.diff(f(T)),color=INK,lw=1,ls="--"); b.plot(np.diff(f(p["kalman"])),color=KAL); b.plot(np.diff(f(p["kalman_l1"])),color=HYB); b.set_title(f"({'cd'[j]}) Speed of the path (px/frame)"); b.set_xlabel("frame"); grid(b)
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="upper center",ncol=4,bbox_to_anchor=(.5,1.02)); save(fig,"known_paths")
def timing():
    import time; from stabilizer.motion import fit_similarity
    fr=frames(clip("nus_regular_2")); g=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in fr]; cv2.setNumThreads(1); R=[]
    for _ in range(3):
        t0=time.perf_counter(); pr=[track_correspondences(a,b) for a,b in zip(g,g[1:])]; t1=time.perf_counter(); st=[fit_similarity(*q) for q in pr]; t2=time.perf_counter(); P=compose_path([s[0] for s in st]); ok=np.array([s[1] for s in st]); t3=time.perf_counter(); smooth_path("kalman",P,ok,30.,(640,360)); t4=time.perf_counter(); S=smooth_path("kalman_l1",P,ok,30.,(640,360)); t5=time.perf_counter(); ap,cr,_=constrain_corrections(correction_matrices(P,S),640,360,.9); t6=time.perf_counter(); [warp_and_crop(f,c,cr) for f,c in zip(fr,ap)]; t7=time.perf_counter(); R.append([t1-t0,t2-t1,t4-t3,t5-t4,t6-t5,t7-t6])
    m=np.median(R,0)*1000; print("TIMING ms total (track,fit,kalman,hybrid,crop,warp)",m.round(1),"per frame",(m/len(fr)).round(3))
for n in sys.argv[1:]: globals()[n]()
