from figs_visual import *
fr=frames(clip("nus_regular_1")); P,ok,o=run(fr,29); v=[warp_and_crop(f,c,o["kalman_l1"][3]) for f,c in zip(fr,o["kalman_l1"][2])]
a,b=[np.stack([f[70:300,345] for f in x],1) for x in(fr,v)]
im=np.vstack([cv2.resize(a,(1800,430),interpolation=cv2.INTER_AREA),np.full((14,1800,3),255,np.uint8),cv2.resize(b,(1800,430),interpolation=cv2.INTER_AREA)]); cv2.imwrite(str(FIG/"cover.png"),im)
