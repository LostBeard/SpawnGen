from tex import *; from show import get; import rendfit as rf
def trace(P,F,o,D):
    H=np.full(len(D),-1); T=np.full(len(D),np.inf); W=np.zeros((len(D),3))
    for k,(a,b,c) in enumerate(F):
        a,b,c=P[a],P[b],P[c]; e,g=b-a,c-a; h=np.cross(D,g); det=h@e; det=np.where(np.abs(det)<1e-12,np.nan,det); s=o-a; v=(h@s)/det; q=np.cross(s,e); w=(D@q)/det; t=(g@q)/det; ok=(v>=-1e-7)&(w>=-1e-7)&(v+w<=1+1e-7)&(t>0)&(t<T); H[ok]=k; T[ok]=t[ok]; W[ok]=np.stack([1-v-w,v,w],1)[ok]
    return H,T,W
a,_=get('read_a_glb'); P=a['vertices'][0].astype(float); F=a['faces'][0].astype(int); U=a['uvs'][0]; tex=a['texture'][0]; print('box',P.min(0),P.max(0),'uv',U.min(0),U.max(0))
o,D,r,u,f=rf.rays(35,20,4); H,T,W=trace(P,F,o,D.reshape(-1,3)); uv=(U[F[H]]*W[...,None]).sum(1); q=img('q_boxtex')[0].reshape(-1,3); print('hit',(H>=0).mean(),'uv seen',uv.min(0),uv.max(0)); n=tex.shape[0]
def samp(uv,mode,wrap,corner,flip):
    x,y=uv[:,0],(1-uv[:,1] if flip else uv[:,1]); x,y=((x*(n-1),y*(n-1)) if corner else (x*n-.5,y*n-.5)); ix=(lambda i:np.clip(i,0,n-1)) if wrap=='clamp' else (lambda i:i%n)
    if mode=='near': return tex[ix(np.round(y).astype(int)),ix(np.round(x).astype(int))]
    x0,y0=np.floor(x).astype(int),np.floor(y).astype(int); a,b=(x-x0)[:,None],(y-y0)[:,None]; return (tex[ix(y0),ix(x0)]*(1-a)+tex[ix(y0),ix(x0+1)]*a)*(1-b)+(tex[ix(y0+1),ix(x0)]*(1-a)+tex[ix(y0+1),ix(x0+1)]*a)*b
for m in ('near','lin'):
    for w in ('clamp','rep'):
        for c in (0,1):
            for fl in (0,1): e=np.abs(samp(uv,m,w,c,fl)-q).max(1); print(m,w,'corners' if c else 'middles','flipped' if fl else '', 'mean',e.mean().round(5),'same',(e<2e-3).mean().round(4))
# the distance: ball with the smoothed shading, box
M=img('q_d_ball_m')[0]; M=(M if M.ndim==2 else M[...,0])>.5; t=.36397; c=((np.arange(64)+.5)/64*2-1); X,Y=np.meshgrid(c,-c); S=img('q_d_ball')[0][...,0]
for k in np.arange(2.80,2.93,.01):
    d=k; sz=(X**2+Y**2)*t*t; disc=d*d-(1+sz)*(d*d-1); hit=disc>0; s=(d-np.sqrt(np.maximum(disc,0)))/(1+sz); pz=d-s; nrm=np.sqrt(1+sz); cos=np.abs((-s*sz+pz)/nrm); sh=.72*np.maximum(.15,cos); both=hit&M; print('k',k.round(3),'outline differs',int((hit!=M).sum()),'shading off',np.abs(sh-S)[both].mean().round(5))
