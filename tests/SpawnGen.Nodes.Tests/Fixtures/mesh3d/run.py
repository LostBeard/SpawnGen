import json,sys,time,urllib.request,urllib.error,os
B='http://127.0.0.1:8199'; H='L:/Projects/SpawnGen/_scratch/probe/mesh/'
def post(p):
    r=urllib.request.Request(B+'/prompt',json.dumps({'prompt':p}).encode(),{'Content-Type':'application/json'})
    try: i=json.load(urllib.request.urlopen(r))['prompt_id']
    except urllib.error.HTTPError as e: return {'refused':e.read().decode()[:900]}
    while True:
        h=json.load(urllib.request.urlopen(f'{B}/history/{i}'))
        if i in h:
            h=h[i]; m=[x[1] for x in h['status']['messages'] if x[0]=='execution_error']; return {'error':(m[0]['node_type'],m[0]['exception_type'],m[0]['exception_message'][:600])} if m else {'ok':h['outputs']}
        time.sleep(.1)
def load(f): return {'class_type':'SpawnGenLoad3DFile','inputs':{'path':H+'in/'+f}}
def case(name,files,ops):
    """files -> Get3DComponents each -> ops (class, inputs; '@k' = the k-th mesh, '@' = the last) -> dump, and a .glb"""
    p={};ms=[]
    for k,f in enumerate(files): p[f'l{k}']=load(f); p[f'm{k}']={'class_type':'Get3DComponents','inputs':{'model_3d':[f'l{k}',0]}}; ms.append([f'm{k}',0])
    last=ms[-1]
    for k,(c,i) in enumerate(ops):
        p[f'o{k}']={'class_type':c,'inputs':{n:(last if v=='@' else ms[int(v[1:])] if isinstance(v,str) and v.startswith('@') else v) for n,v in i.items()}}; last=[f'o{k}',0]
    p['info']={'class_type':'GetMeshInfo','inputs':{'mesh':last}}; p['d']={'class_type':'SpawnGenDumpMesh','inputs':{'mesh':last,'name':name,'folder':H+'out','info':['info',1]}}
    p['f']={'class_type':'MeshToFile3D','inputs':{'mesh':last}}; p['s']={'class_type':'SaveGLB','inputs':{'mesh':['f',0],'filename_prefix':'meshprobe/'+name}}
    return post(p)
