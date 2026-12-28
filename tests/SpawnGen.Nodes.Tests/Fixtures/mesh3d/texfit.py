from tex import img; from show import get,glb; import numpy as np, json; from PIL import Image
import torch, torch.nn.functional as F
np.set_printoptions(precision=5,suppress=True,linewidth=200)
src,_=get('read_a_glb'); mr=src['metallic_roughness'][0]; print('metal = blue',np.abs(img('ti_metal')[0]-mr[...,2:3]).max(),'or with the factor .3',np.abs(img('ti_metal')[0]-mr[...,2:3]*.3).max()); print('rough = green',np.abs(img('ti_rough')[0]-mr[...,1:2]).max()); print('base = texture',np.abs(img('ti_base')[0]-src['texture'][0]).max(),'normal',np.abs(img('ti_norm')[0]-src['normal_map'][0]).max())
i=np.fromfile('in/tex.raw','<f4').reshape(8,8,3); g=np.fromfile('in/tex2.raw','<f4').reshape(4,4,3)
a,_=get('mesh_ap1'); print('apply base only: texture as given',np.abs(a['texture'][0]-i).max(),'| 8 bit',np.abs(a['texture'][0]-np.round(i*255)/255).max(),'| old mr kept',np.abs(a['metallic_roughness'][0]-mr).max())
a,_=get('mesh_ap2'); m=a['metallic_roughness'][0]; gray=lambda x:(x.mean(2),x[...,0],x@np.float32([.299,.587,.114]),x@np.float32([.2126,.7152,.0722]))
for n,x in zip(('mean','red','601','709'),gray(i)): print('  green from roughness by',n,np.abs(m[...,1]-x).max())
for n,x in zip(('mean','red'),gray(g)):
    t=torch.from_numpy(np.ascontiguousarray(x))[None,None]
    for mode in ('nearest','bilinear','bicubic','area'): y=F.interpolate(t,(8,8),mode=mode,**({'align_corners':False} if mode in('bilinear','bicubic') else {}))[0,0].numpy(); print('  metallic',n,mode,'blue',round(float(np.abs(m[...,2]-y).max()),5),'| occlusion red',round(float(np.abs(m[...,0]-y).max()),5))
print('normal map as given',np.abs(a['normal_map'][0]-i).max()); print('tangents',a['tangents'][0,[0,4,8,12,16,20]].round(4).tolist())
a,_=get('mesh_ap3'); m=a['metallic_roughness'][0]; print('roughness only: r',np.unique(m[...,0])[:3],'g-given',np.abs(m[...,1]-g[...,0]).max(),'b',np.unique(m[...,2])[:4])
j,_=glb('../../comfyui-ref/output/meshprobe/applied_00001_.glb'); print('glb',list(j['meshes'][0]['primitives'][0]['attributes'].items()),json.dumps(j['materials'])[:600])
Image.fromarray((np.concatenate([np.kron(img(n)[0],np.ones((6,6,1))) for n in ('uv_a','uv_l','uv_n')],1)*255).astype('uint8')).save('uv.png')
for n in ('uv_a','uv_l','uv_n'): c,k=np.unique((img(n)[0]*255).round().astype(int).reshape(-1,3),axis=0,return_counts=True); print(n,[(x.tolist(),int(y)) for x,y in sorted(zip(c,k),key=lambda q:-q[1])[:6]])
