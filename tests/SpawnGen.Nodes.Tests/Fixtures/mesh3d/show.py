import json,struct,sys,glob,numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=230,threshold=60)
def get(n):
    j=json.load(open(f'out/{n}.json')); return {k:np.fromfile('out/'+v['file'],{'torch.int64':'<i8','torch.float32':'<f4','torch.int32':'<i4','torch.bool':'?','torch.float16':'<f4'}[v['dtype']]).reshape(v['shape']) for k,v in j['values'].items() if 'shape' in v},j
def glb(f):
    b=open(f,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+n]); return j,b[28+n:]
if __name__=='__main__':
    a,j=get('read_a_glb'); print('A None:',[k for k,v in j['values'].items() if v.get('text')=='None']); print('A v',a['vertices'][0,:5].tolist(),'n',a['normals'][0,[0,8]].tolist(),'uv',a['uvs'][0,:4].tolist(),'f',a['faces'][0,:3].tolist())
    print('A tex',a['texture'][0,0,:3].tolist(),'mr',a['metallic_roughness'][0,1,:3].tolist())
    a,_=get('read_b_glb'); print('B v',a['vertices'][0].tolist()); print('B col',a['vertex_colors'][0,[0,1,7,8,13]].tolist()); print('B f',a['faces'][0,[0,1,12,13]].tolist())
    a,_=get('read_c_glb'); print('C order v0',a['vertices'][0,[0,8,31,32,40]].tolist(),'col',a['vertex_colors'][0,[0,3,8,32]].tolist(),'uv',a['uvs'][0,[0,8,9]].tolist())
    a,_=get('read_d_glb'); print('D f',a['faces'][0].tolist()); 
    a,_=get('read_f_obj'); print('F v',a['vertices'][0].tolist(),'f',a['faces'][0].tolist(),'n',a['normals'][0].tolist(),'uv',a['uvs'][0].tolist(),'c',a['vertex_colors'][0].tolist())
    a,_=get('read_g_stl'); print('G n',a['normals'][0].tolist())
    for n in ('a_glb','b_glb','c_glb'):
        j,b=glb(f'../../comfyui-ref/output/meshprobe/read_{n}_00001_.glb'); print('GLB',n,json.dumps(j)[:2300])
