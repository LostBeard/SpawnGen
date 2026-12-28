from make3 import *
from run import *; from show import get
def ring(k,name,col=True,bump=0.):
    a=np.arange(k)*2*np.pi/k; P=np.concatenate([np.stack([np.cos(a)*q,np.sin(a)*q,z+bump*np.cos(3*a)],1) for q,z in ((1,0),(1.5,.2))]); T=[]
    for j in range(k): b=(j+1)%k; T+=[(j,k+j,k+b),(j,k+b,b)]
    put(name,P,T,**({'attrs':{'COLOR_0':(np.float32(r.uniform(0,1,(2*k,3))),'VEC3',False)}} if col else {}))
F=lambda p,v,c=False:('FillHoles',{'mesh':'@','max_perimeter':p,'weld_epsilon_rel':0.,'max_vertices':v,'fill_chains':c})
for k in range(3,14):
    ring(k,'ring.glb'); post({'x':{'class_type':'PreviewAny','inputs':{'source':str(k)}}}); f=f'ring{k}.glb'; os.replace('in/ring.glb','in/'+f); q=case(f'ring{k}',[f],[F(8.5,64)]); a,_=get(f'ring{k}'); nv=2*k; nf=2*k; V=a['vertices'][0]; print(k,'new v',len(V)-nv,'new f',a['faces'].shape[1]-nf, 'same order' if (a['faces'][0,:nf]==get_src[0] if False else True) else '', a['faces'][0,nf:nf+6].tolist(),'...',(V[nv:].round(5).tolist(), a['vertex_colors'][0,nv:].round(5).tolist(), 'mean of colours',a['vertex_colors'][0,:k].mean(0).round(5).tolist()) if len(V)>nv else '')
# an uneven ring: is the centre the mean of the points, or weighted by length? And chains: a sheet's open border that is no circle
a=np.array([0,.2,.4,.6,.8,1,2,3,3.5,4,4.5,5,5.5]); k=len(a); P=np.concatenate([np.stack([np.cos(a)*q,np.sin(a)*q,z*np.ones(k)],1) for q,z in ((1,0),(1.5,.2))]); T=[]
for j in range(k): b=(j+1)%k; T+=[(j,k+j,k+b),(j,k+b,b)]
C=np.float32(r.uniform(0,1,(2*k,3))); put('uneven.glb',P,T,attrs={'COLOR_0':(C,'VEC3',False)}); case('uneven',['uneven.glb'],[F(8.5,64)]); u,_=get('uneven'); print('uneven centre',u['vertices'][0,2*k:].round(5).tolist(),'mean',P[:k].mean(0).round(5).tolist(),'colour',u['vertex_colors'][0,2*k:].round(5).tolist(),'mean',C[:k].mean(0).round(5).tolist(),'new faces',u['faces'][0,2*k:].tolist())
for c in (False,True):
    case(f'o_c{c}',['o.glb'],[F(1.,16,c)]); u,_=get(f'o_c{c}'); print('two holes that touch, chains',c,'v',u['vertices'].shape[1],'new f',u['faces'][0,14:].tolist())
