from make import *
r=np.random.default_rng(9)
def put(name,P,I,**k): g=G(); g.j['meshes']=[{'primitives':[g.prim(np.float32(P),np.uint32(np.ravel(I)),**k)]}]; g.j['nodes']=[{'mesh':0}]; g.j['scenes'][0]['nodes']=[0]; g.save(name)
# L: a 12 x 12 sheet with five holes: one triangle, one square, an L of three squares, a hexagon round a vertex, a slit of two squares; colours, UVs
n=13; X,Y=np.meshgrid(np.arange(n),np.arange(n)); P=np.stack([X.ravel(),Y.ravel(),.05*X.ravel()*Y.ravel()/n],1)/10.; T=[]
drop={(2,2,0),(5,2,0),(5,2,1),(8,2,0),(8,2,1),(9,2,0),(9,2,1),(8,3,0),(8,3,1),(2,8,0),(2,8,1),(3,8,0),(3,8,1)}
for y in range(n-1):
    for x in range(n-1):
        q=y*n+x
        for h,t in enumerate(((q,q+1,q+n+1),(q,q+n+1,q+n))):
            if (x,y,h) not in drop and 8*n+8 not in t: T.append(t)
put('l.glb',P,T,attrs={'COLOR_0':(np.float32(r.uniform(0,1,(len(P),3))),'VEC3',False),'TEXCOORD_0':(np.float32(P[:,:2]),'VEC2',False)})
# M: a closed box without its top (one hole of 4), unwelded; N: a tube of 20 sides open at both ends (two holes of 20), and two holes that touch in one vertex
p,_,u,i=box((.01,.01,.01)); put('m.glb',p,i.reshape(-1,3)[[k for k in range(12) if k not in (8,9)]])
k=20; a=np.arange(k)*2*np.pi/k; P=np.concatenate([np.stack([np.cos(a),np.sin(a),z*np.ones(k)],1)*.004 for z in (0,3)]); put('n.glb',P,[[j,(j+1)%k,k+(j+1)%k] for j in range(k)]+[[j,k+(j+1)%k,k+j] for j in range(k)])
P=np.array([[x,y,0] for y in range(4) for x in range(4)])*.005; put('o.glb',P,[t for y in range(3) for x in range(3) if (x,y) not in ((1,1),(2,2)) for t in ((y*4+x,y*4+x+1,y*4+x+5),(y*4+x,y*4+x+5,y*4+x+4))])
