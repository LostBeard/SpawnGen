from make3 import *
from run import *; from show import get
m=100; th=np.linspace(0,np.pi,m//2+1); P=[(0,0,1)]+[(np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)) for t in th[1:-1] for p in np.arange(m)*2*np.pi/m]+[(0,0,-1)]; T=[]; R=m//2-1
for j in range(m): T.append((0,1+j,1+(j+1)%m)); T.append((len(P)-1,1+(R-1)*m+(j+1)%m,1+(R-1)*m+j))
for q in range(R-1):
    for j in range(m): a=1+q*m+j; b=1+q*m+(j+1)%m; T+=[(a,a+m,b),(b,a+m,b+m)]
P=np.array(P); put('ball.glb',P,T,attrs={'COLOR_0':(np.float32(P*.5+.5),'VEC3',False),'NORMAL':(np.float32(P),'VEC3',False),'TEXCOORD_0':(np.float32(P[:,:2]),'VEC2',False)})
p,n_,u,i=box(); put('boxf.glb',p,i); n=41; X,Y=np.meshgrid(np.arange(n)/40.,np.arange(n)/40.); q=(np.arange(n-1)[:,None]*n+np.arange(n-1)).ravel(); put('sheet.glb',np.stack([X.ravel(),Y.ravel(),np.where(X.ravel()>.5,X.ravel()-.5,0)],1),np.stack([q,q+1,q+n+1,q,q+n+1,q+n],1))
D=lambda t,mode='midpoint',**k:('DecimateMesh',{'mesh':'@','target_face_count':t,'placement_mode':mode,**{'placement_mode.'+a:b for a,b in k.items()}}); full=json.load(urllib.request.urlopen(B+'/object_info/DecimateMesh'))['DecimateMesh']['input']['required']['placement_mode'][1]['options'][1]['inputs']['required']; q0={k:v[1]['default'] for k,v in full.items()}; print('qem options',q0)
import time as T_
for n,f,o in (('ball0','ball.glb',D(0)),('ball_more','ball.glb',D(50000)),('ball1000','ball.glb',D(1000)),('ball100','ball.glb',D(100)),('ball1000q','ball.glb',D(1000,'qem',**q0)),('sheet50','sheet.glb',D(50)),('sheet8','sheet.glb',D(8)),('box4','boxf.glb',D(4))):
    t=T_.time(); r=case('dec_'+n,[f],[o])
    if 'ok' not in r: print(n,str(r)[:300]); continue
    a,j=get('dec_'+n); v=a['vertices'][0]; fc=a['faces'][0]; e=np.linalg.norm(v,axis=1); c=v[fc].mean(1); s=''
    if 'ball' in n: s=f"radius {e.min():.4f}..{e.max():.4f}, face centres from {np.linalg.norm(c,axis=1).min():.4f}; colour error {np.abs(a['vertex_colors'][0]-(v*.5+.5)).max():.3f}" if 'vertex_colors' in a else f'radius {e.min():.4f}..{e.max():.4f}'
    if 'sheet' in n: s=f"height error {np.abs(v[:,2]-np.where(v[:,0]>.5,v[:,0]-.5,0)).max():.4f}, x {v[:,0].min():.3f}..{v[:,0].max():.3f}, area {np.linalg.norm(np.cross(v[fc[:,1]]-v[fc[:,0]],v[fc[:,2]]-v[fc[:,0]]),axis=1).sum()/2:.4f} (whole: {.5+.5*2**.5:.4f})"
    print(n,'v',len(v),'f',len(fc),sorted(k for k in a if k not in('vertices','faces','face_counts','vertex_counts')),s,f'{T_.time()-t:.1f} s')
