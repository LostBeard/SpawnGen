from make import *
# I: a tent of 9 faces round one point, 18 degrees from one to the next: neighbours are under a crease of 30, the first and the last are not. J: two boxes that touch in one edge, and one loose triangle turned the other way
k=9; R=[(math.cos(a*math.pi/k),math.sin(a*math.pi/k)) for a in range(k+1)]; P=np.float32([[0,0,0]]+[[x,y,0] for x,y in R]+[[x,y,3] for x,y in R]); I=[]
for a in range(k): I+=[1+a,2+a,2+a+k+1, 1+a,2+a+k+1,1+a+k+1]
g=G(); g.j['meshes']=[{'primitives':[g.prim(P,np.uint32(I))]}]; g.j['nodes']=[{'mesh':0}]; g.j['scenes'][0]['nodes']=[0]; g.save('i.glb')
p,_,_,i=box(shared=True); p2=p+np.float32([2,2,0]); q=np.concatenate([p,p2]); f=np.concatenate([i,i+8]).reshape(-1,3); f=np.concatenate([f,np.uint16([[0,3,1]])]); u=np.float32(np.random.default_rng(3).uniform(0,1,(16,2)))
g=G(); g.j['meshes']=[{'primitives':[g.prim(q,np.uint32(f.ravel()),attrs={'TEXCOORD_0':(u,'VEC2',False)})]}]; g.j['nodes']=[{'mesh':0}]; g.j['scenes'][0]['nodes']=[0]; g.save('j.glb')
# K: pairs of points 0.2 to 3 grid steps apart, on both sides of zero, for the weld's rounding
r=np.random.default_rng(5); base=r.uniform(-1,1,(60,3)); base[:20]*=1e-3; P=np.float32(np.repeat(base,3,0)+r.uniform(-1,1,(180,3))*np.repeat(np.linspace(.002,.03,60),3)[:,None]); g=G(); g.j['meshes']=[{'primitives':[g.prim(P,np.uint32(np.arange(180)),attrs={'COLOR_0':(np.float32(r.uniform(0,1,(180,3))),'VEC3',False)})]}]; g.j['nodes']=[{'mesh':0}]; g.j['scenes'][0]['nodes']=[0]; g.save('k.glb')
