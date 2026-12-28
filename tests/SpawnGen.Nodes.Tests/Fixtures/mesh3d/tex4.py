from tex import *
U=lambda m,**k:('UnwrapMesh',{'mesh':m,'segmenter':'pec','resolution':256,'padding':1,'weld_distance':0.0,**k})
def tell(n):
    a,j=get(n); print('  ',n,{k:v.shape for k,v in a.items()}); return a
if go('unwrap',['a.glb','sball.glb','ball.glb','l.glb'],{'a':U('@0'),'s':U('@1'),'n':('MeshSmoothNormals',{'mesh':'@2','crease_angle':180.0}),'b':U(['n',0]),'l':U('@3')},[('m0',0,'mesh_ua0'),('a',0,'mesh_ua'),('s',0,'mesh_us'),('n',0,'mesh_un'),('b',0,'mesh_ub'),('l',0,'mesh_ul')]):
    for n in ('mesh_ua0','mesh_ua','mesh_us','mesh_un','mesh_ub','mesh_ul'): a=tell(n)
    n,_=get('mesh_un'); b,_=get('mesh_ub')
    if 'normals' in b:
        from scipy.spatial import cKDTree; d,i=cKDTree(n['vertices'].reshape(-1,3)).query(b['vertices'].reshape(-1,3)); print('ball: normals carried over, off by',np.abs(b['normals'].reshape(-1,3)-n['normals'].reshape(-1,3)[i]).max(),'place',d.max())
    a,_=get('mesh_ua'); print('box normals',np.unique(a['normals'].reshape(-1,3).round(3),axis=0)[:8].tolist() if 'normals' in a else None)
