from make3 import *
from run import *; from show import get
import os
def img(name): 
    a=json.load(open(f'out/{name}.json'))['tensors']; k,v=next(iter(a.items())); return np.fromfile('out/'+name+'_value_f32_'+'x'.join(map(str,v['shape']))+'.raw','<f4').reshape(v['shape'])
def go(name,files,nodes,outs):
    """nodes: {id: (class, inputs)}; '@k' = the k-th mesh; outs: [(id, slot, name)] dumped with SpawnGenDumpAny / DumpMesh"""
    p={}
    for k,f in enumerate(files): p[f'l{k}']=load(f); p[f'm{k}']={'class_type':'Get3DComponents','inputs':{'model_3d':[f'l{k}',0]}}
    for i,(c,x) in nodes.items(): p[i]={'class_type':c,'inputs':{n:([f'm{v[1:]}',0] if isinstance(v,str) and v.startswith('@') else v) for n,v in x.items()}}
    for i,s,n in outs: p['d_'+n]={'class_type':'SpawnGenDumpAny','inputs':{'value':[i,s],'name':n,'folder':H+'out'}} if not n.startswith('mesh_') else {'class_type':'SpawnGenDumpMesh','inputs':{'mesh':[i,s],'name':n,'folder':H+'out'}}
    r=post(p); print('##',name,'ok' if 'ok' in r else str(r)[:400]); return 'ok' in r
def show(n):
    j=json.load(open(f'out/{n}.json')); 
    for k,v in j['tensors'].items(): print('   ',n,k,v)
if __name__=='__main__':
    if go('texture to image',['a.glb'],{'t':('MeshTextureToImage',{'mesh':'@0'})},[('t',0,'ti_base'),('t',1,'ti_metal'),('t',2,'ti_rough'),('t',3,'ti_occ'),('t',4,'ti_norm')]): [show(n) for n in ('ti_base','ti_metal','ti_rough','ti_occ','ti_norm')]
    if go('texture to image, none',['sball.glb'],{'t':('MeshTextureToImage',{'mesh':'@0'})},[('t',0,'tn_base'),('t',1,'tn_metal'),('t',3,'tn_occ'),('t',4,'tn_norm')]): [show(n) for n in ('tn_base','tn_metal','tn_occ','tn_norm')]
    if go('uv atlas',['a.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':64})},[('t',0,'uv_a')]): show('uv_a')
    if go('uv atlas, sheet',['l.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':64})},[('t',0,'uv_l')]): show('uv_l')
    if go('apply',['a.glb'],{'i':('SpawnGenLoadImageRaw',{'path':H+'in/tex.raw','batch':1,'width':8,'height':8}),'g':('SpawnGenLoadImageRaw',{'path':H+'in/tex2.raw','batch':1,'width':4,'height':4}),'t':('ApplyTextureToMesh',{'mesh':'@0','base_color':['i',0]}),'u':('ApplyTextureToMesh',{'mesh':'@0','base_color':['i',0],'metallic':['g',0],'roughness':['i',0],'occlusion':['g',0],'normal_map':['i',0]}),'v':('ApplyTextureToMesh',{'mesh':'@0','base_color':['i',0],'roughness':['g',0]}),'f':('MeshToFile3D',{'mesh':['u',0]}),'s':('SaveGLB',{'mesh':['f',0],'filename_prefix':'meshprobe/applied'})},[('t',0,'mesh_ap1'),('u',0,'mesh_ap2'),('v',0,'mesh_ap3')]):
        for n in ('mesh_ap1','mesh_ap2','mesh_ap3'):
            a,j=get(n); print(n,{k:v.shape for k,v in a.items() if k not in('vertices','faces','uvs','normals')},{k:v['text'] for k,v in j['values'].items() if k.startswith(('material.','occl','unlit'))})
        r=np.random.default_rng(1)
    go('uv atlas without uvs',['sball.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':64})},[('t',0,'uv_n')])
