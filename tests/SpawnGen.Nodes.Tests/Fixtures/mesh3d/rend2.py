from rend import *; from show import get
import rendfit as rf
B='#000000'
def R2(m,mode,cam=None,**k): return R(m,mode,cam,**{'background':B,**k})
if __name__=='__main__':
    big=np.float32([(0,0,0),(1,0,0),(1,1,0),(0,1,0)])*[3,1,1]+[5,2,-7]; put('rfar.glb',np.float32(big),np.uint32([(0,1,2),(0,2,3)])); put('rback.glb',np.float32([(0,0,0),(1,0,0),(1,1,0),(0,1,0)]),np.uint32([(0,2,1),(0,3,2)]))
    n={'g':O(35.0,20.0,4.0),'c':O(0.0,0.0,6.0),'i':('Load3DAdvanced',{'model_file':'none','viewport_state':{'model_3d_info':[{'position':{'x':.5,'y':.25,'z':0.0},'rotation':{'x':0.0,'y':.5,'z':0.0},'scale':{'x':2.0,'y':1.0,'z':1.0}}]},'width':64,'height':64}),
       'iq':('Load3DAdvanced',{'model_file':'none','viewport_state':{'model_3d_info':[{'position':{'x':.5,'y':.25,'z':0.0},'quaternion':{'x':0.0,'y':0.24740396,'z':0.0,'w':0.96891242},'scale':{'x':2.0,'y':1.0,'z':1.0}}]},'width':64,'height':64})}
    outs=[]
    for k,x in {'ballsolid':R2('@0','solid','c'),'ballnormal':R2('@0','normal','c'),'ballvc':R2('@0','vertex colors','c'),'balltexless':R2('@0','texture','c'),'boxtex':R2('@1','texture','g'),'boxsolid':R2('@1','solid','g'),'boxvc':R2('@1','vertex colors','g'),'boxnormal':R2('@1','normal','g'),
        'd_far':R2('@2','solid'),'d_ball':R2('@0','solid'),'d_box':R2('@1','solid'),'back':R2('@3','solid','g'),'backn':R2('@3','normal','g'),'wide':R2('@4','solid',width=128,height=64),'tall':R2('@4','solid',width=64,height=128),'movedq':R2('@4','solid','c',model_3d_info=['iq',1])}.items(): n['x'+k]=x; outs+=[('x'+k,0,'q_'+k),('x'+k,1,'q_'+k+'_m')]
    if go('render 2',['sball.glb','a.glb','rfar.glb','rback.glb','rsq.glb'],n,outs):
        for i,s,nm in outs:
            if s: continue
            a=img(nm)[0]; m=img(nm+'_m')[0]; m=(m if m.ndim==2 else m[...,0])>.5; y,x=np.where(m); print(f'{nm:14s}',a.shape,'covers',(int(x.min()),int(x.max()),int(y.min()),int(y.max()),len(x)) if len(x) else None,'mean',a[m].mean(0).round(4).tolist() if len(x) else '','min',a[m].min(0).round(4).tolist() if len(x) else '')
