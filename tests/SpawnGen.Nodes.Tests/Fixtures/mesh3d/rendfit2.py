from tex import *; from show import get
import io
# 1. the automatic view: shading gives the field of view, the outline the distance
from scipy.optimize import least_squares
S=img('r_default')[0][...,0]; M=img('r_defaultm')[0]; M=(M if M.ndim==2 else M[...,0])>.5; c=((np.arange(64)+.5)/64*2-1); X,Y=np.meshgrid(c,-c); r=least_squares(lambda t:(.72/np.sqrt(1+t[0]**2*(X**2+Y**2))-S)[M],[.3]); t=r.x[0]; print('half tan',t,'fov',2*np.degrees(np.arctan(t)),'off',np.abs(r.fun).max())
def cover(n): m=img(n+'_m')[0] if n!='r_default' else img('r_defaultm')[0]; return (m if m.ndim==2 else m[...,0])>.5
for n,w,h in (('r_default',1,1),('q_d_far',3,1)):
    ok=[]; m=cover(n)
    for d in np.linspace(.5,12,11501):
        a=(np.abs(X)*t*d<w/2)&(np.abs(Y)*t*d<h/2)
        if (a==m).all(): ok.append(d)
    R=np.hypot(w,h)/2; print(n,'distance',ok[0] if ok else None,ok[-1] if ok else None,'of the radius',R,'->',(ok[0]/R,ok[-1]/R) if ok else '','candidates: 1/sin',1/np.sin(np.arctan(t)),'1/tan',1/t)
# 2. vertex colours of the ball
a,_=get('mesh_us') ; from make3 import *
import glob
j,b=__import__('show').glb('in/sball.glb'); at=j['meshes'][0]['primitives'][0]; 
def acc(i): A=j['accessors'][i]; v=j['bufferViews'][A['bufferView']]; k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[A['type']]; ty={5126:'<f4',5125:'<u4',5123:'<u2'}[A['componentType']]; return np.frombuffer(b,ty,A['count']*k,v.get('byteOffset',0)+A.get('byteOffset',0)).reshape(-1,k)
P=acc(at['attributes']['POSITION']); print('ball attributes',list(at['attributes']),'radius',np.linalg.norm(P,axis=1).max(),'middle',(P.min(0)+P.max(0))/2)
if 'COLOR_0' in at['attributes']:
    C=acc(at['attributes']['COLOR_0']); q=img('q_ballvc')[0]; m=cover('q_ballvc'); f=32/np.tan(np.radians(17.5)); 
    from scipy.spatial import cKDTree; ys,xs=np.where(m); T=cKDTree(P); res=[]
    for y,x in zip(ys,xs):
        D=np.array([(x+.5-32)/f,-(y+.5-32)/f,-1.]); o=np.array([0,0,6.]); A=D@D; B=2*o@D; K=o@o-np.linalg.norm(P,axis=1).max()**2; dis=B*B-4*A*K
        if dis>0: p=o+D*(-B-np.sqrt(dis))/2/A; res.append((C[T.query(p)[1]][:3],q[y,x]))
    u,v=np.array([r[0] for r in res]).ravel(),np.array([r[1] for r in res]).ravel(); s=lambda z:np.where(z<=.0031308,z*12.92,1.055*np.maximum(z,1e-9)**(1/2.4)-.055)
    print('as they are',np.abs(u-v).mean(),'to sRGB',np.abs(s(u)-v).mean(),'to linear',np.abs(np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4)-v).mean())
# 3. the box: which texels are shown
q=img('q_boxtex')[0]; src,_=get('read_a_glb'); tex=src['texture'][0]; fl=q.reshape(-1,3); d=np.abs(fl[:,None]-tex.reshape(1,-1,3)).max(-1).min(1); print('pixels that are exactly a texel',(d<1e-4).mean())
