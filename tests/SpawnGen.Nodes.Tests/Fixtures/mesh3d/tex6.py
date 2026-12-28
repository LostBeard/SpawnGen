from tex2 import *
import sys
def grid(name,n,f,flat=False,size=1.0,flip=False):
    """a sheet over [0,1]^2, z = f(x, y), UV = x, 1-y; normals from the faces"""
    t=np.linspace(0,1,n); X,Y=np.meshgrid(t,t); Z=f(X,Y); P=np.stack([X,Y,Z],-1).reshape(-1,3).astype('f4'); U=np.stack([X,1-Y],-1).reshape(-1,2).astype('f4'); i=np.arange(n*n).reshape(n,n); a,b,c,d=i[:-1,:-1].ravel(),i[:-1,1:].ravel(),i[1:,1:].ravel(),i[1:,:-1].ravel(); F=np.concatenate([np.stack([a,b,c],1),np.stack([a,c,d],1)]).astype('u4')
    if flip: F=F[:,::-1]
    from make3 import put; put(name,P,F,attrs={'TEXCOORD_0':(U,'VEC2',False)}); return P,F
if __name__=='__main__':
    wave=lambda x,y:.02*np.sin(2*np.pi*3*x)*np.cos(2*np.pi*2*y)
    grid('nlow.glb',2,lambda x,y:0*x); grid('nhigh.glb',129,wave); grid('nramp.glb',2,lambda x,y:.02*x); grid('nflip.glb',129,wave,flip=True); grid('nfar.glb',2,lambda x,y:0*x+.3)
    N=lambda l,h,**k:('BakeNormalMapFromMesh',{'low_poly':l,'high_poly':h,'resolution':64,'cage_distance':.05,'ignore_backfaces':True,**k})
    A=lambda l,h,**k:('BakeAmbientOcclusion',{'low_poly':l,'high_poly':h,'resolution':64,'samples':64,'max_distance':.5,'strength':1.0,'bias':.01,**k})
    ok=go('normal maps',['nlow.glb','nhigh.glb','nramp.glb','nflip.glb','nfar.glb'],{'s':N('@0','@0'),'w':N('@0','@1'),'r':N('@0','@2'),'f':N('@0','@3'),'g':N('@0','@3',ignore_backfaces=False),'d':N('@0','@4'),'a':A('@0','@0'),'aw':A('@0','@1')},[(k,0,'n_'+k) for k in ('s','w','r','f','g','d')]+[('a',0,'ao_flat'),('aw',0,'ao_wave')])
    if ok:
        c=(np.arange(64)+.5)/64; X,V=np.meshgrid(c,c); Y=1-V; zx=.02*2*np.pi*3*np.cos(2*np.pi*3*X)*np.cos(2*np.pi*2*Y); zy=-.02*2*np.pi*2*np.sin(2*np.pi*3*X)*np.sin(2*np.pi*2*Y); w=np.stack([-zx,-zy,1+0*zx],-1); w/=np.linalg.norm(w,axis=-1,keepdims=True)
        for k in 'swrfgd': a=img('n_'+k)[0]; print(k,a.shape,'middle',a[32,32],'corner',a[0,0],'min',a.min((0,1)),'max',a.max((0,1)))
        a=img('n_w')[0]*2-1; print('wave against the calculated: mean',np.abs(a-w).mean((0,1)),'max',np.abs(a-w).max((0,1)),'inside',np.abs(a-w)[2:-2,2:-2].max()); print('  with green turned',np.abs(a*[1,-1,1]-w).mean((0,1)))
        for n in ('ao_flat','ao_wave'): a=img(n)[0]; print(n,a.shape,'min',a.min(),'mean',a.mean(),'max',a.max(),'grey',np.abs(a[...,0]-a[...,1]).max())
