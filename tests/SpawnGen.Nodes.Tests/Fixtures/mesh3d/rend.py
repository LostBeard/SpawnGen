from tex6 import *; from cam import O,C
from make3 import put
R=lambda m,mode='auto',cam=None,**k:('RenderMesh',{'mesh':m,'mode':mode,'width':64,'height':64,'background':'#204060',**({'camera_info':[cam,0]} if cam else {}),**k})
if __name__=='__main__':
    # a unit square in the xy plane facing +z, and a box; from the front at distance 4, vertical field of view 35
    put('rsq.glb',np.float32([(0,0,0),(1,0,0),(1,1,0),(0,1,0)]),np.uint32([(0,1,2),(0,2,3)]))
    n={'f':O(0.0,0.0,4.0),'g':O(35.0,20.0,4.0),'o':O(0.0,0.0,4.0,camera_type='orthographic'),'z':O(0.0,0.0,4.0,zoom=2.0)}
    outs=[]
    for c in 'fgoz':
        for m in ('solid','normal','depth'): n[f's{c}{m[0]}']=R('@0',m,c); outs+= [(f's{c}{m[0]}',0,f'r_{c}_{m}')]
        outs+=[(f's{c}s',1,f'r_{c}_mask')]
    n['d']=R('@0','solid'); outs+=[('d',0,'r_default'),('d',1,'r_defaultm')]; n['tx']=R('@1','auto','g'); n['vc']=R('@2','auto'); outs+=[('tx',0,'r_box'),('vc',0,'r_vc')]
    if go('render',['rsq.glb','a.glb','sball.glb'],n,outs):
        for i,s,nm in outs:
            a=img(nm)[0]; a=a if a.ndim==3 else a[...,None]; m=np.abs(a-a[0,0]).sum(-1)>1e-4; y,x=np.where(m); print(f'{nm:12s}',a.shape,'ground',a[0,0].round(4).tolist(),'covers',(int(x.min()),int(x.max()),int(y.min()),int(y.max())) if len(x) else None,'middle of it',a[int(y.mean()),int(x.mean())].round(4).tolist() if len(x) else '', 'values',np.unique(a[m].round(4)).shape[0] if len(x) else 0)
