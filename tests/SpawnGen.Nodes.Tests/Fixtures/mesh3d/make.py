# small 3D files with what tends to go wrong; numpy and Pillow only
import json, struct, io, math, numpy as np
from PIL import Image
def png(w,h,f):
    a=np.zeros((h,w,3),np.uint8)
    for y in range(h):
        for x in range(w): a[y,x]=f(x,y)
    b=io.BytesIO(); Image.fromarray(a).save(b,'PNG'); return b.getvalue()
class G:
    def __init__(s): s.bin=b''; s.j={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[]}],'nodes':[],'meshes':[],'accessors':[],'bufferViews':[]}
    def view(s,b): s.bin+=b'\0'*(-len(s.bin)%4); s.j['bufferViews'].append({'buffer':0,'byteOffset':len(s.bin),'byteLength':len(b)}); s.bin+=b; return len(s.j['bufferViews'])-1
    def acc(s,a,t,norm=False):
        a=np.asarray(a); c={'float32':5126,'uint16':5123,'uint32':5125,'uint8':5121}[a.dtype.name]; d={'bufferView':s.view(a.tobytes()),'componentType':c,'count':len(a),'type':t}
        if norm: d['normalized']=True
        if t=='VEC3' and c==5126: d['min']=a.min(0).tolist(); d['max']=a.max(0).tolist()
        s.j['accessors'].append(d); return len(s.j['accessors'])-1
    def prim(s,pos,idx,**k):
        at={'POSITION':s.acc(np.float32(pos),'VEC3')}
        for n,(a,t,norm) in k.get('attrs',{}).items(): at[n]=s.acc(a,t,norm)
        p={'attributes':at}
        if idx is not None: p['indices']=s.acc(np.asarray(idx),'SCALAR')
        if 'material' in k: p['material']=k['material']
        if 'mode' in k: p['mode']=k['mode']
        return p
    def tex(s,b): s.j.setdefault('images',[]).append({'bufferView':s.view(b),'mimeType':'image/png'}); s.j.setdefault('textures',[]).append({'source':len(s.j['images'])-1}); return len(s.j['textures'])-1
    def save(s,f):
        s.bin+=b'\0'*(-len(s.bin)%4); s.j['buffers']=[{'byteLength':len(s.bin)}]; j=json.dumps(s.j).encode(); j+=b' '*(-len(j)%4)
        open('in/'+f,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(j)+len(s.bin))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(s.bin),b'BIN\0')+s.bin)
def box(sz=(1,1,1),shared=False):
    P=[];N=[];U=[];I=[]
    F=[((0,0,1),[(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]),((0,0,-1),[(1,-1,-1),(-1,-1,-1),(-1,1,-1),(1,1,-1)]),((1,0,0),[(1,-1,1),(1,-1,-1),(1,1,-1),(1,1,1)]),((-1,0,0),[(-1,-1,-1),(-1,-1,1),(-1,1,1),(-1,1,-1)]),((0,1,0),[(-1,1,1),(1,1,1),(1,1,-1),(-1,1,-1)]),((0,-1,0),[(-1,-1,-1),(1,-1,-1),(1,-1,1),(-1,-1,1)])]
    for n,c in F:
        b=len(P); P+=[tuple(a*s for a,s in zip(q,sz)) for q in c]; N+=[n]*4; U+=[(0,1),(1,1),(1,0),(0,0)]; I+=[b,b+1,b+2,b,b+2,b+3]
    if shared:
        K=sorted(set(P)); I=[K.index(P[i]) for i in I]; return np.float32(K),None,None,np.uint16(I)
    return np.float32(P),np.float32(N),np.float32(U),np.uint16(I)
# A: one textured box, normals, a rotated and moved node; material with factors and all maps
g=G(); p,n,u,i=box(); c=g.tex(png(8,8,lambda x,y:(230,90,60) if (x//2+y//2)%2 else (40,160,230))); mr=g.tex(png(4,4,lambda x,y:(0,40*x,60*y))); nm=g.tex(png(4,4,lambda x,y:(128,128,255))); em=g.tex(png(4,4,lambda x,y:(10*x,20*y,5))); oc=g.tex(png(4,4,lambda x,y:(60*x,0,0)))
g.j['materials']=[{'pbrMetallicRoughness':{'baseColorTexture':{'index':c},'baseColorFactor':[.5,.75,1,1],'metallicFactor':.3,'roughnessFactor':.6,'metallicRoughnessTexture':{'index':mr}},'normalTexture':{'index':nm},'emissiveTexture':{'index':em},'emissiveFactor':[1,.5,.25],'occlusionTexture':{'index':oc},'doubleSided':True}]
g.j['meshes']=[{'primitives':[g.prim(p,i,attrs={'NORMAL':(n,'VEC3',False),'TEXCOORD_0':(u,'VEC2',False)},material=0)]}]; g.j['nodes']=[{'mesh':0,'rotation':[0,math.sin(math.pi/8),0,math.cos(math.pi/8)],'translation':[1,2,3]}]; g.j['scenes'][0]['nodes']=[0]; g.save('a.glb')
# B: a parent that scales unevenly and a child with a matrix (mirrored); two primitives: colours RGBA as bytes, and no normals or colours, no indices
g=G(); p,_,_,i=box(shared=True); col=np.uint8([[30*k,255-30*k,k*7,255-k*20] for k in range(len(p))]); tri=np.float32([[0,0,0],[1,0,0],[0,1,0],[0,0,2],[1,0,2],[0,1,2]])
g.j['meshes']=[{'primitives':[g.prim(p,i,attrs={'COLOR_0':(col,'VEC4',True)})]},{'primitives':[g.prim(tri,None)]}]
g.j['nodes']=[{'children':[1,2],'scale':[2,1,.5]},{'mesh':0,'translation':[0,3,0]},{'mesh':1,'matrix':[-1,0,0,0, 0,1,0,0, 0,0,1,0, 5,0,0,1]}]; g.j['scenes'][0]['nodes']=[0]; g.save('b.glb')
# C: colours only on the first of two primitives of one mesh, UVs only on the second; the same mesh used by two nodes
g=G(); p,_,_,i=box((.5,.5,.5),True); q,n,u,k=box((.2,.2,.2)); g.j['materials']=[{'pbrMetallicRoughness':{'baseColorFactor':[.2,.4,.6,1]}},{'pbrMetallicRoughness':{'baseColorFactor':[1,0,0,1]}}]
g.j['meshes']=[{'primitives':[g.prim(p,i,attrs={'COLOR_0':(np.float32([[k/8,.5,1-k/8] for k in range(8)]),'VEC3',False)},material=0),g.prim(q,np.uint32(k),attrs={'NORMAL':(n,'VEC3',False),'TEXCOORD_0':(u,'VEC2',False)},material=1)]}]
g.j['nodes']=[{'mesh':0},{'mesh':0,'translation':[2,0,0]}]; g.j['scenes'][0]['nodes']=[0,1]; g.save('c.glb')
# D: a strip and a fan (modes 5 and 6), lines (mode 1) beside them; E: a ridge of 12 facets for the creases, unwelded, with nearly equal points
g=G(); s=np.float32([[0,0,0],[0,1,0],[1,0,0],[1,1,0],[2,0,0]]); g.j['meshes']=[{'primitives':[g.prim(s,None,mode=5),g.prim(s+np.float32([0,0,1]),None,mode=6),g.prim(s,None,mode=1)]}]; g.j['nodes']=[{'mesh':0}]; g.j['scenes'][0]['nodes']=[0]; g.save('d.glb')
P=[];r=np.random.default_rng(1)
for a in range(12):
    x0,x1=a,a+1; y0,y1=[(.1*a*a if a<6 else 3.6-.9*(a-6)) for a in (a,a+1)]
    for t in ([(x0,y0,0),(x1,y1,0),(x1,y1,2)],[(x0,y0,0),(x1,y1,2),(x0,y0,2)]): P+=t
P=np.float32(P)+np.float32(r.uniform(-2e-6,2e-6,(len(P),3))); g=G(); g.j['meshes']=[{'primitives':[g.prim(P,np.uint32(np.arange(len(P))),attrs={'COLOR_0':(np.float32(r.uniform(0,1,(len(P),3))),'VEC3',False)})]}]; g.j['nodes']=[{'mesh':0}]; g.j['scenes'][0]['nodes']=[0]; g.save('e.glb')
open('in/f.obj','w').write('o x\nv 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 1 1 0 0 0 1\nv 0 1 0 1 1 1\nv 0 0 1\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1\nf -5//1 -4//1 -1//1\n')
v=np.float32([[0,0,0],[1,0,0],[0,1,0],[0,0,0],[0,1,0],[0,0,1]]); open('in/g.stl','wb').write(b'x'*80+struct.pack('<I',2)+b''.join(struct.pack('<3f',0,0,1)+v[3*t:3*t+3].tobytes()+b'\0\0' for t in range(2)))
open('in/h.stl','w').write('solid s\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid s\n')
