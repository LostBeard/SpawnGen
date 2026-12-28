from make3 import *
from run import *; from show import get
import time as T_
# two balls that pass through each other, a box in a box (a double wall), and the ball and the sharp box of the other tests
def ball(m,c,s): 
    th=np.linspace(0,np.pi,m//2+1); P=[(0,0,1)]+[(np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)) for t in th[1:-1] for p in np.arange(m)*2*np.pi/m]+[(0,0,-1)]; T=[]; R=m//2-1
    for j in range(m): T.append((0,1+j,1+(j+1)%m)); T.append((len(P)-1,1+(R-1)*m+(j+1)%m,1+(R-1)*m+j))
    for q in range(R-1):
        for j in range(m): a=1+q*m+j; b=1+q*m+(j+1)%m; T+=[(a,a+m,b),(b,a+m,b+m)]
    return np.array(P)*s+np.array(c),np.array(T)
a,ta=ball(48,(0,0,0),1); b,tb=ball(48,(1.2,0,0),1); put('two.glb',np.concatenate([a,b]),np.concatenate([ta,tb+len(a)]),attrs={'COLOR_0':(np.float32(np.concatenate([a,b])*.25+.5),'VEC3',False)})
p,_,_,i=box(shared=True); f=i.reshape(-1,3); put('hollow.glb',np.concatenate([p,p*.8]),np.concatenate([f,f[:,::-1]+8]))
def fit(src,dst,k,off=(0,0,0)):
    from show import glb
    j,b=glb('in/'+src); a=j['accessors'][j['meshes'][0]['primitives'][0]['attributes']['POSITION']]; v=j['bufferViews'][a['bufferView']]; raw=bytearray(open('in/'+src,'rb').read()); start=len(raw)-len(b)+v.get('byteOffset',0); P=np.frombuffer(bytes(raw[start:start+a['count']*12]),'<f4').reshape(-1,3)*k+np.float32(off); raw[start:start+a['count']*12]=np.float32(P).tobytes(); open('in/'+dst,'wb').write(raw)
fit('ball.glb','sball.glb',.4); fit('boxf.glb','sbox.glb',.35); fit('two.glb','stwo.glb',.2,(-.12,0,0)); fit('hollow.glb','shollow.glb',.4); fit('sheet.glb','ssheet.glb',.8,(-.4,-.4,-.2))
full=json.load(urllib.request.urlopen(B+'/object_info/RemeshMesh'))['RemeshMesh']['input']['required']; opt={o['key']:{'sign_mode.'+k:v[1]['default'] for k,v in o['inputs']['required'].items()} for o in full['sign_mode'][1]['options']}
def R(res,mode='udf',**k): return ('RemeshMesh',{'mesh':'@','resolution':res,'sign_mode':mode,**opt[mode],'band':1.,'project_back':0.,'fix_poles':False,'smooth_iters':0,'drop_small_components':.01,'precluster_max_verts':20000000,**k})
def parts(f,n):
    r=np.arange(n)
    while True:
        s=r.copy(); [np.minimum.at(s,f[:,k],s[f].min(1)) for k in range(3)]
        if (s==r).all(): return len(np.unique(r[f[:,0]]))
        r=s
for n,f,o in [(f'{m}_{x}_{q}','s'+x+'.glb',R(q,m)) for m in opt for x in ('ball','box','two','hollow','sheet') for q in (64,)]+[('udf_ball_128','sball.glb',R(128)),('udf_ball_p1','sball.glb',R(64,project_back=1.)),('udf_ball_s3','sball.glb',R(64,smooth_iters=3)),('udf_ball_drop','sball.glb',('RemeshMesh',{**R(64)[1],'sign_mode.drop_inverted_components':True})),('udf_hollow_drop','shollow.glb',('RemeshMesh',{**R(64)[1],'sign_mode.drop_inverted_components':True,'sign_mode.drop_enclosed_components':True})),('udf_ball_b2','sball.glb',R(64,band=2.)),('sdf_box_noqef','sbox.glb',('RemeshMesh',{**R(64,'sdf')[1],'sign_mode.qef':False}))]:
    t=T_.time(); r=case('rm_'+n,[f],[o])
    if 'ok' not in r: print(n,str(r)[:260]); continue
    a,j=get('rm_'+n); v=a['vertices'][0].astype(float); fc=a['faces'][0]; e=np.sort(np.concatenate([fc[:,[0,1]],fc[:,[1,2]],fc[:,[2,0]]]),1); _,c=np.unique(e,axis=0,return_counts=True); vol=np.einsum('ij,ij->i',v[fc[:,0]],np.cross(v[fc[:,1]],v[fc[:,2]])).sum()/6; L=np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1)
    print(f"{n:16} v {len(v):6} f {len(fc):6} parts {parts(fc,len(v))} open edges {(c==1).sum()} shared by >2 {(c>2).sum()} volume {vol:7.4f} box {v.min(0).round(3).tolist()}..{v.max(0).round(3).tolist()} edge {L.min():.4f}..{L.max():.4f}",('radius %.4f..%.4f'%(np.linalg.norm(v,axis=1).min(),np.linalg.norm(v,axis=1).max())) if '_ball' in n else (('off the box %.4f'%np.abs(np.abs(v).max(1)-.35).max()) if 'box' in n else ''),[k for k in a if k in('uvs','normals','vertex_colors')],f'{T_.time()-t:.1f} s')
