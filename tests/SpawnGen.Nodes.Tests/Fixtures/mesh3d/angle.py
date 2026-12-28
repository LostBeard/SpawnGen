from tex import *
def ask(cases):
    p={}
    for k,(h,v,z) in enumerate(cases): p[f'a{k}']={'class_type':'CameraAngle','inputs':{'horizontal_angle':h,'vertical_angle':v,'zoom':z}}; p[f'd{k}']={'class_type':'SpawnGenDumpAny','inputs':{'value':[f'a{k}',1],'name':f'an_{k}','folder':H+'out'}}; p[f'c{k}']={'class_type':'SpawnGenDumpAny','inputs':{'value':[f'a{k}',0],'name':f'ac_{k}','folder':H+'out'}}
    r=post(p); assert 'ok' in r,str(r)[:300]; g=lambda n:json.load(open(f'out/{n}.json',encoding='utf-8'))['text']; return [(g(f'an_{k}'),g(f'ac_{k}')) for k in range(len(cases))]
def runs(name,xs,mk):
    r=ask([mk(x) for x in xs]); last=None
    for x,(t,c) in zip(xs,r):
        if t!=last: print(name,x,'->',t); last=t
    return r
if __name__=='__main__':
    runs('horizontal',range(0,361),lambda h:(h,0,5.0)); runs('vertical',range(-30,61),lambda v:(0,v,5.0)); r=runs('zoom',[round(i*.1,1) for i in range(101)],lambda z:(0,0,z)); print('camera zoom',[(round(i*.1,1),r[i][1]['zoom']) for i in range(0,101,10)]); print(r[30][1]); json.dump([[h,v,z,*a] for (h,v,z),a in zip([(45,30,5.0),(200,-20,2.0),(359,60,9.5),(360,-30,0.0)],ask([(45,30,5.0),(200,-20,2.0),(359,60,9.5),(360,-30,0.0)]))],open('angle.json','w'),indent=1); print(open('angle.json').read()[:900])
