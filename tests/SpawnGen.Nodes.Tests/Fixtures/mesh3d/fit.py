from show import get; import numpy as np, itertools
def weld_fit(src,dst,eps_rel=0,eps_abs=0):
    a,_=get(src); b,_=get(dst); v=a['vertices'][0]; w=b['vertices'][0]; c=a['vertex_colors'][0]; d=np.linalg.norm((v.max(0)-v.min(0)).astype(np.float32)); eps=eps_abs or eps_rel*d
    for name,q in (('round v/e',np.round(v/eps)),('floor v/e',np.floor(v/eps)),('round (v-min)/e',np.round((v-v.min(0))/eps)),('floor (v-min)/e',np.floor((v-v.min(0))/eps)),('trunc v/e',np.trunc(v/eps))):
        u,first,inv=np.unique(q.astype(np.int64),axis=0,return_index=True,return_inverse=True); inv=inv.ravel()
        if len(u)!=len(w): print('  ',dst,name,len(u),'groups, wanted',len(w)); continue
        cnt=np.bincount(inv); mean=np.stack([np.bincount(inv,v[:,k])/cnt for k in range(3)],1); last=np.zeros(len(u),int); last[inv]=np.arange(len(v)); cm=np.stack([np.bincount(inv,c[:,k])/cnt for k in range(3)],1)
        print('  ',dst,name,'| position first',np.abs(v[first]-w).max(),'last',np.abs(v[last]-w).max(),'mean',np.abs(mean-w).max(),'| colour mean',np.abs(cm-b['vertex_colors'][0]).max(),'| faces same',b['faces'].shape==a['faces'].shape and (inv[a['faces'][0]]==b['faces'][0]).all())
weld_fit('read_e_glb','weld_e',1e-5); weld_fit('k_r','k_w01',0,.01); weld_fit('k_r','k_w03',.01)
def smooth180(src,dst,tols=(0,1e-6,1e-5,1e-4)):
    a,_=get(src); b,_=get(dst); v=a['vertices'][0].astype(float); f=a['faces'][0]; n=b['normals'][0]; d=np.linalg.norm(v.max(0)-v.min(0)); fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); ln=np.linalg.norm(fn,axis=1,keepdims=True); un=fn/np.maximum(ln,1e-20)
    ang=np.stack([np.arccos(np.clip(np.sum((lambda x,y:x*y)(*[(e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-20)) for e in (v[f[:,(k+1)%3]]-v[f[:,k]],v[f[:,(k+2)%3]]-v[f[:,k]])]),1),-1,1)) for k in range(3)],1)
    for t in tols:
        inv=np.arange(len(v)) if t==0 else np.unique(np.round(v/(t*d)).astype(np.int64),axis=0,return_inverse=True)[1].ravel()
        for wn,W in (('area',[fn]*3),('equal',[un]*3),('angle',[un*ang[:,[k]] for k in range(3)])):
            s=np.zeros((inv.max()+1,3)); [np.add.at(s,inv[f[:,k]],W[k]) for k in range(3)]; s/=np.maximum(np.linalg.norm(s,axis=1,keepdims=True),1e-20); e=np.abs(s[inv]-n).max()
            if e<2e-3: print('  ',dst,'tolerance',t,wn,'worst',e)
print('smooth'); smooth180('read_a_glb','smooth_a'); smooth180('read_e_glb','smooth_e'); smooth180('i_r','i180'); smooth180('j_r','j180'); smooth180('k_r','k_s')
for n in ('i30','i17','i180','j60','e30','a30'): b,_=get(n); print(n,'vertices',b['vertices'].shape[1],'uvs' in b,'first normals',b['normals'][0,:4].round(4).tolist(),'faces',b['faces'][0,:4].tolist())
