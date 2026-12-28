from rend import *; from make3 import put; from tex2 import write
from show import get
R3=lambda m,mode='solid',cam=None,**k:('RenderMesh',{'mesh':m,'mode':mode,'width':1024,'height':1024,'background':'#000000',**({'camera_info':cam} if cam else {}),**k})
put('rtri.glb',np.float32([(0,0,0),(2,0,0),(0,1,.5)]),np.uint32([(0,1,2)]))
V=lambda c:('Load3DAdvanced',{'model_file':'none','viewport_state':{'camera_info':c},'width':64,'height':64})
n={'v1':V({'position':{'x':0.0,'y':0.0,'z':6.0},'target':{'x':1.0,'y':0.0,'z':0.0},'quaternion':{'x':0.0,'y':0.0,'z':0.0,'w':1.0},'fov':35,'zoom':1,'cameraType':'perspective'}),'v2':V({'position':{'x':0.0,'y':0.0,'z':6.0},'target':{'x':1.0,'y':0.0,'z':0.0},'fov':35,'zoom':1,'cameraType':'perspective'}),'v3':V({'position':{'x':0.0,'y':0.0,'z':6.0},'target':{'x':0.0,'y':0.0,'z':0.0}}),
   'a':R3('@0'),'b':R3('@1'),'c':R3('@0','solid',['v1',2]),'d':R3('@0','solid',['v2',2]),'e':R3('@0','solid',['v3',2]),'t':R3('@2')}
need={'a':[],'b':[],'c':['v1'],'d':['v2'],'e':['v3'],'t':[]}
for k in 'abcdet':
    if go(k,['rsq.glb','sball.glb','rtri.glb'],{x:n[x] for x in need[k]+[k]},[(k,1,'w_'+k)]):
        m=img('w_'+k)[0]; m=(m if m.ndim==2 else m[...,0])>.5; y,x=np.where(m); print('  ',k,(int(x.min()),int(x.max()),int(y.min()),int(y.max())) if len(x) else 'nothing',len(x))
m=img('w_a')[0]; m=(m if m.ndim==2 else m[...,0])>.5; w=np.where(m.any(0))[0]; f=512/np.tan(np.radians(20)); lo,hi=.5*f/(len(w)/2+.5),.5*f/(len(w)/2-.5); print('square: d/R between',lo/.70710678,hi/.70710678,'| 1/.35 =',1/.35,'1.04 cot',1.04/np.tan(np.radians(20)),'.98/sin',.98/np.sin(np.radians(20)))
