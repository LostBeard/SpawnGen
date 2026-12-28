from tex import *; from show import glb; import glob
I={'i':('SpawnGenLoadImageRaw',{'path':H+'in/tex.raw','batch':1,'width':8,'height':8}),'g':('SpawnGenLoadImageRaw',{'path':H+'in/tex2.raw','batch':1,'width':4,'height':4})}
def save(n,m): return {n+'f':('MeshToFile3D',{'mesh':[m,0]}),n+'s':('SaveGLB',{'mesh':[n+'f',0],'filename_prefix':'meshprobe/'+n})}
for n,x in (('nm_base',{}),('nm_metal',{'metallic':['g',0]}),('nm_occ',{'occlusion':['g',0]})):
    if go(n,['sball.glb'],{**I,'t':('ApplyTextureToMesh',{'mesh':'@0','base_color':['i',0],**x}),**save(n,'t')},[('t',0,'mesh_'+n)]):
        a,j=get('mesh_'+n); print('  mesh',{k:v['text'] for k,v in j['values'].items() if k.startswith(('material','occl','unlit'))}); f=sorted(glob.glob(f'../../comfyui-ref/output/meshprobe/{n}_*.glb'))[-1]; print('  file',json.dumps(glb(f)[0].get('materials'))[:400])
