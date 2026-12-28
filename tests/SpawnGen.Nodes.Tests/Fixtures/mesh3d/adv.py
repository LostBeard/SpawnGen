from rend import *; import urllib.request
cam={'position':{'x':1.0,'y':2.0,'z':3.0},'target':{'x':0.0,'y':0.0,'z':0.0},'fov':35,'zoom':1,'cameraType':'perspective'}; other={**cam,'zoom':3}; info=[{'position':{'x':1.0,'y':0.0,'z':0.0},'quaternion':{'x':0,'y':0,'z':0,'w':1},'scale':{'x':1,'y':1,'z':1}}]
def run(name,nodes,outs):
    p={'l':load('a.glb')}; p.update({k:{'class_type':c,'inputs':i} for k,(c,i) in nodes.items()})
    for i,s,nm in outs: p['d_'+nm]={'class_type':'SpawnGenDumpAny','inputs':{'value':[i,s],'name':nm,'folder':H+'out'}}
    r=post(p); print('##',name,json.dumps({k:v for k,v in (r.get('ok') or r).items()} if isinstance(r,dict) else r)[:900]); return 'ok' in r
say=lambda n:print('   ',n,json.dumps(json.load(open(f'out/{n}.json',encoding='utf-8')).get('text'))[:260])
W={'width':640,'height':480}
if run('preview plain',{'p':('Preview3DAdvanced',{'model_3d':['l',0],'viewport_state':{},**W})},[('p',1,'pv_i'),('p',2,'pv_c'),('p',3,'pv_w')]): [say(n) for n in ('pv_i','pv_c','pv_w')]
if run('preview state',{'p':('Preview3DAdvanced',{'model_3d':['l',0],'viewport_state':{'camera_info':cam,'model_3d_info':info},**W})},[('p',1,'pv_i'),('p',2,'pv_c')]): [say(n) for n in ('pv_i','pv_c')]
if run('preview input and state',{'v':('Load3DAdvanced',{'model_file':'none','viewport_state':{'camera_info':other},**W}),'p':('Preview3DAdvanced',{'model_3d':['l',0],'viewport_state':{'camera_info':cam},'camera_info':['v',2],**W})},[('p',2,'pv_c')]): say('pv_c')
if run('save',{'p':('Save3DAdvanced',{'model_3d':['l',0],'filename_prefix':'adv/x','viewport_state':{'camera_info':cam},**W})},[('p',2,'pv_c')]): say('pv_c')
h=json.load(urllib.request.urlopen('http://127.0.0.1:8199/history?max_items=4')); print('ui',[json.dumps(o)[:420] for x in h.values() for k,o in x['outputs'].items() if k=='p'])
