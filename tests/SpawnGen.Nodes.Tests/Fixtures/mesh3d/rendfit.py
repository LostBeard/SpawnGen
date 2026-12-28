from tex import *
def rays(yaw,pitch,d,fov=35.,zoom=1.,n=64):
    y,p=np.radians([yaw,pitch]); f=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)]); pos=f*d; r=np.array([np.cos(y),0,-np.sin(y)]); u=np.cross(f,r); t=np.tan(np.radians(fov)/2)/zoom; c=((np.arange(n)+.5)/n*2-1); X,Y=np.meshgrid(c,-c); D=X[...,None]*r*t+Y[...,None]*u*t-f; return pos,D,r,u,f
for nm,a in (('f',(0,0,4)),('g',(35,20,4)),('z',(0,0,4,35.,2.))):
    pos,D,r,u,f=rays(*a); s=-pos[2]/D[...,2]; P=pos+D*s[...,None]; inside=(P[...,0]>0)&(P[...,0]<1)&(P[...,1]>0)&(P[...,1]<1)&(s>0); m=img('r_%s_mask'%nm)[0]; m=m if m.ndim==2 else m[...,0]; print(nm,'mask differs',int((inside!=(m>.5)).sum()),'of',int(inside.sum()))
    S=img('r_%s_solid'%nm)[0][...,0][inside]; Z=img('r_%s_depth'%nm)[0][...,0][inside]; dist=(s*np.linalg.norm(D,axis=-1))[inside]; plane=s[inside]; L=D/np.linalg.norm(D,axis=-1,keepdims=True); cos=np.abs(L[...,2])[inside]; 
    for n2,x in (('cos of the view angle',cos),('z distance',plane),('ray distance',dist),('1/ray',1/dist),('1/z',1/plane)):
        for n3,y in (('solid',S),('depth',Z)):
            if x.std()<1e-9: continue
            A=np.stack([x,np.ones_like(x)],1); k,res,_,_=np.linalg.lstsq(A,y,rcond=None); print('   ',n3,'linear in',n2,'k',k.round(4),'off',float(np.abs(A@k-y).max().round(5)))
    print('   depth range',Z.min(),Z.max(),'ray distance',dist.min().round(4),dist.max().round(4),'solid',S.min(),S.max(),'cos',cos.min().round(4),cos.max().round(4))
