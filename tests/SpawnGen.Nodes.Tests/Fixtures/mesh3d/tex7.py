from tex6 import *; from make3 import put
def wall(name,h,both=False):
    P=np.float32([(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,0),(0,1,0),(0,1,h),(0,0,h)]); F=np.uint32([(0,1,2),(0,2,3),(4,5,6),(4,6,7)]); put(name,P,F)
if __name__=='__main__':
    bump=lambda x,y:.03*np.exp(-((x-.3)**2+(y-.8)**2)/.01)       # one bump, high up on the left
    grid('nbump.glb',129,bump); grid('nrampy.glb',2,lambda x,y:.02*y); grid('nlow.glb',2,lambda x,y:0*x); wall('nwall.glb',.4)
    N=lambda l,h,**k:('BakeNormalMapFromMesh',{'low_poly':l,'high_poly':h,'resolution':64,'cage_distance':.05,'ignore_backfaces':True,**k})
    A=lambda l,h,**k:('BakeAmbientOcclusion',{'low_poly':l,'high_poly':h,'resolution':64,'samples':1024,'max_distance':2.0,'strength':1.0,'bias':.001,**k})
    if go('bump, wall',['nlow.glb','nbump.glb','nrampy.glb','nwall.glb'],{'b':N('@0','@1'),'y':N('@0','@2'),'w':A('@0','@3'),'s':A('@0','@3',max_distance=.2),'h':A('@0','@3',strength=.5),'t':A('@0','@3',strength=1.5),'o':A('@0','@3',samples=16),'l':A('@0','@3',bias=.05)},[('b',0,'n_b'),('y',0,'n_y')]+[(k,0,'ao_'+k) for k in 'wshtol']):
        c=(np.arange(64)+.5)/64; X,V=np.meshgrid(c,c); Y=1-V; g=bump(X,Y); zx=-2*(X-.3)/.01*g; zy=-2*(Y-.8)/.01*g; w=np.stack([-zx,-zy,1+0*zx],-1); w/=np.linalg.norm(w,axis=-1,keepdims=True); a=img('n_b')[0]*2-1; e=lambda q:np.round(np.abs(q-w).mean((0,1)),4)
        print('bump: as calculated',e(a),'| green turned',e(a*[1,-1,1]),'| picture upside down',e(a[::-1]),'| both',e(a[::-1]*[1,-1,1])); print('ramp in y: green',img('n_y')[0][32,32],'(above .5 would be down: the normal leans to -y)')
        rng=np.random.default_rng(0); n=200000; u,v=rng.random(n),rng.random(n); ph=2*np.pi*u
        def occ(x,y,kind,reach,bias): 
            z=np.sqrt(1-v) if kind=='cos' else v; r=np.sqrt(1-z*z); dx,dy=r*np.cos(ph),r*np.sin(ph); t=np.where(dx<0,-x/np.where(dx<0,dx,-1),1e9); py=y+t*dy; pz=bias+t*z; return ((t<reach)&(py>0)&(py<1)&(pz<.4)&(pz>0)).mean()
        dl,dh=2**.5,(2+.16)**.5; cols=(0,3,8,16,32,60)
        for k,reach,b in (('w',2,.001),('s',.2,.001),('l',2,.05)):
            m=img('ao_'+k)[0][...,0]; print(k,'measured',[round(float(m[28:36,x].mean()),4) for x in cols])
            for kind in ('cos','uni'):
                for nm,d in (('low',dl),('high',dh)): print('     ',kind,'diagonal of',nm,[round(1-occ(c[x],.5,kind,reach*d,b*d),4) for x in cols])
        f=lambda k:img('ao_'+k)[0][...,0]; o=1-f('w'); print('strength .5: 1 - s*o',np.abs(f('h')-(1-.5*o)).max(),'or power',np.abs(f('h')-f('w')**.5).max(),'| 1.5:',np.abs(f('t')-np.clip(1-1.5*o,0,1)).max(),'or power',np.abs(f('t')-f('w')**1.5).max()); print('16 samples: mean off',(f('o')-f('w')).mean(),'noise',(f('o')-f('w')).std(),'steps',np.unique(np.round(f('o')*16,3))[:6])
