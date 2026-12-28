from tex2 import *
rng=np.random.default_rng(0); n=400000; ph=2*np.pi*rng.random(n); v=rng.random(n); z=np.sqrt(1-v); r=np.sqrt(v); dx,dy=r*np.cos(ph),r*np.sin(ph); c=(np.arange(64)+.5)/64; d=(2+.16)**.5; cols=(0,3,8,16,32,60)
def occ(x,y,reach,lift,along,tmin):
    ox,oy,oz=x+along*dx,y+along*dy,lift+along*z; t=np.where(dx<0,-ox/np.where(dx<0,dx,-1),1e9); py=oy+t*dy; pz=oz+t*z; return ((t>tmin)&(t<reach)&(py>0)&(py<1)&(pz<.4)&(pz>0)).mean()
m=img('ao_l')[0][...,0]; b=.05*d; print('measured            ',[round(float(m[24:40,x].mean()),3) for x in cols])
for nm,k in (('lift only',(b,0,0)),('along the ray only',(0,b,0)),('lift and nothing near',(b,0,b)),('nothing near only',(0,0,b)),('lift and half near',(b,0,b/2)),('lift and along',(b,b,0))): print(f'{nm:20s}',[round(float(1-occ(c[x],.5,2*d,*k)),3) for x in cols])
