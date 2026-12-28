from run import *; from show import get; import numpy as np
def rep(n,r,keys=('vertices','faces','uvs','normals','vertex_colors'),k=6):
    if 'ok' not in r: print('##',n,str(r)[:700]); return
    a,j=get(n); print('##',n,'|',(j['info'] or '').replace('\n',' / '),'| material',[x for x in j['values'] if x.startswith('material.')][:2],'tex',[x for x in ('texture','normal_map','emissive') if x in a])
    for x in keys:
        if x in a: print('    ',x,a[x].shape,a[x][0,:k].tolist())
run=lambda n,f,o,**k: rep(n,case(n,f,o),**k)
rot=lambda x,y,z:('RotateMesh',{'mesh':'@','mode':'euler_xyz','mode.angle_x':x,'mode.angle_y':y,'mode.angle_z':z})
q=lambda w,x,y,z:('RotateMesh',{'mesh':'@','mode':'quaternion','mode.qw':w,'mode.qx':x,'mode.qy':y,'mode.qz':z})
run('rot_x90',['a.glb'],[rot(90.,0.,0.)],keys=('vertices','normals'),k=2); run('rot_xyz',['a.glb'],[rot(30.,45.,60.)],keys=('vertices','normals'),k=2); run('rot_q',['a.glb'],[q(1.,.5,0.,0.)],keys=('vertices','normals'),k=2); run('rot_q0',['a.glb'],[q(0.,0.,0.,0.)],keys=('vertices',),k=2)
M=lambda *m:('MergeMeshes',{f'meshes.mesh{i}':f'@{x}' for i,x in enumerate(m)})
run('merge_ab',['a.glb','b.glb'],[M(0,1)],k=0); a,_=get('merge_ab'); print('     colours a',a.get('vertex_colors',np.zeros((1,1,1)))[0,0].tolist(),'b',a.get('vertex_colors',np.zeros((1,25,1)))[0,-1].tolist(),'faces from',a['faces'][0,12].tolist())
run('merge_ba',['b.glb','a.glb'],[M(0,1)],k=1); run('merge_ce',['c.glb','e.glb'],[M(0,1)],k=1); run('merge_dg',['d.glb','g.stl'],[M(0,1)],k=1); run('merge_aa',['a.glb','a.glb'],[M(0,1)],k=1)
W=lambda r,a=0.:('WeldVertices',{'mesh':'@','epsilon_rel':r,'epsilon_abs':a})
run('weld_e',['e.glb'],[W(1e-5)],k=30); run('weld_e0',['e.glb'],[W(0.)],k=0); run('weld_a',['a.glb'],[W(1e-5)],k=9); run('weld_e_abs',['e.glb'],[W(1e-5,1.5)],k=30); run('weld_c',['c.glb'],[W(1e-5)],k=3)
S=lambda c:('MeshSmoothNormals',{'mesh':'@','crease_angle':c})
run('smooth_a',['a.glb'],[S(180.)],keys=('normals',),k=5); run('smooth_e',['e.glb'],[S(180.)],keys=('normals',),k=6); run('smooth_we',['e.glb'],[W(1e-5),S(180.)],keys=('vertices','normals','faces'),k=30); run('smooth_we30',['e.glb'],[W(1e-5),S(30.)],keys=('vertices','normals','faces','vertex_colors'),k=60); run('smooth_b0',['b.glb'],[S(60.)],keys=('vertices','normals','faces'),k=40)
