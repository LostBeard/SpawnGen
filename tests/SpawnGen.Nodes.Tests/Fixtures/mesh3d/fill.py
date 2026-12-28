from run import *; from show import get; import numpy as np
F=lambda p=.03,w=1e-5,v=16,c=False:('FillHoles',{'mesh':'@','max_perimeter':p,'weld_epsilon_rel':w,'max_vertices':v,'fill_chains':c})
for n,f,o in (('l0','l.glb',[F(0.)]),('l1','l.glb',[F(1.)]),('l035','l.glb',[F(.35)]),('l9','l.glb',[F(99.)]),('l9v4','l.glb',[F(99.,v=4)]),('l1c','l.glb',[F(1.,c=True)]),('l1w0','l.glb',[F(1.,0.)]),('m','m.glb',[F(1.)]),('mdef','m.glb',[F()]),('mw0','m.glb',[F(1.,0.)]),('n16','n.glb',[F(1.)]),('n20','n.glb',[F(1.,v=20)]),('o','o.glb',[F(1.)])):
    r=case('fill_'+n,[f],o)
    if 'ok' not in r: print(n,r); continue
    a,j=get('fill_'+n); b,_=get('fill_'+n) ; print(n,'v',a['vertices'].shape[1],'f',a['faces'].shape[1],sorted(k for k in a if k not in('vertices','faces')))
r=case('l_r',['l.glb'],[]); s,_=get('l_r'); print('source v',s['vertices'].shape[1],'f',s['faces'].shape[1])
a,_=get('fill_l1'); nv=s['vertices'].shape[1]; nf=s['faces'].shape[1]; print('same vertices first',(a['vertices'][0,:nv]==s['vertices'][0]).all() if a['vertices'].shape[1]>=nv else None,'same faces first',(a['faces'][0,:nf]==s['faces'][0]).all())
print('new vertices',a['vertices'][0,nv:].round(4).tolist()); print('new faces',a['faces'][0,nf:].tolist())
a,_=get('fill_m'); print('M v',a['vertices'][0].round(4).tolist(),'f',a['faces'][0].tolist())
