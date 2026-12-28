from run import *
W=lambda r,a=0.:('WeldVertices',{'mesh':'@','epsilon_rel':r,'epsilon_abs':a}); S=lambda c:('MeshSmoothNormals',{'mesh':'@','crease_angle':c})
for n,f,o in (('i30','i.glb',[S(30.)]),('i17','i.glb',[S(17.)]),('i180','i.glb',[S(180.)]),('j60','j.glb',[S(60.)]),('j180','j.glb',[S(180.)]),('e30','e.glb',[S(30.)]),('k_w01','k.glb',[W(0.,.01)]),('k_w03','k.glb',[W(.01)]),('k_s','k.glb',[S(180.)]),('k_r','k.glb',[]),('i_r','i.glb',[]),('j_r','j.glb',[]),('a30','a.glb',[S(30.)])):
    r=case(n,[f],o); print(n,'ok' if 'ok' in r else r)
