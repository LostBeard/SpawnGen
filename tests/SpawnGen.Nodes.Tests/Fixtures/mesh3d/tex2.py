from tex import *; from show import glb
from PIL import Image; import io, struct
np.set_printoptions(linewidth=220)
def write(name,quads,strips=None):
    """quads: list of (x0,y0,x1,y1) in UV; each its own 4 points and 2 faces"""
    P=[];U=[];F=[]
    for q,(x0,y0,x1,y1) in enumerate(quads):
        b=len(P); P+= [(x0,y0,q*.1),(x1,y0,q*.1),(x1,y1,q*.1),(x0,y1,q*.1)]; U+=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]; F+=[b,b+1,b+2,b,b+2,b+3]
    P=np.float32(P);U=np.float32(U);F=np.uint32(F); parts=[P.tobytes(),U.tobytes(),F.tobytes()]; off=[0,len(parts[0]),len(parts[0])+len(parts[1])]
    j={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0}],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'TEXCOORD_0':1},'indices':2}]}],'buffers':[{'byteLength':sum(map(len,parts))}],'bufferViews':[{'buffer':0,'byteOffset':o,'byteLength':len(p)} for o,p in zip(off,parts)],
       'accessors':[{'bufferView':0,'componentType':5126,'count':len(P),'type':'VEC3','min':P.min(0).tolist(),'max':P.max(0).tolist()},{'bufferView':1,'componentType':5126,'count':len(U),'type':'VEC2'},{'bufferView':2,'componentType':5125,'count':len(F),'type':'SCALAR'}]}
    t=json.dumps(j).encode(); t+=b' '*(-len(t)%4); d=b''.join(parts); open('in/'+name,'wb').write(struct.pack('<4sII',b'glTF',2,28+len(t)+len(d))+struct.pack('<I4s',len(t),b'JSON')+t+struct.pack('<I4s',len(d),b'BIN\0')+d)
def pic(n,step=1):
    a=(img(n)[0]*255).round().astype(int); names={(33,33,33):'.',(0,0,0):'#',(31,119,180):'0',(255,127,14):'1',(44,160,44):'2',(214,39,40):'3',(148,103,189):'4',(140,86,75):'5',(227,119,194):'6',(127,127,127):'7',(188,189,34):'8',(23,190,207):'9'}
    for r in a[::step]: print('   ',''.join(names.get(tuple(p),'?') for p in r[::step]))
if __name__=='__main__':
    write('q1.glb',[(.125,.125,.5,.5),(.375,.375,.75,.75),(.8,.1,.95,.3)])      # two over each other, one alone
    write('q12.glb',[(i%4/4+.03,i//4/4+.03,i%4/4+.22,i//4/4+.22) for i in range(12)])
    for n in ('q1','q12'):
        if go(n,[n+'.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':64})},[('t',0,'uv_'+n)]): pic('uv_'+n)
    print('a bottom rows'); a=(img('uv_a')[0,...,1]*255).round().astype(int); print(a[-2:]); print('a corner'); print(a[:3,:6]); print(a[-3:,-6:])
    if go('ball unwrapped',['sball.glb'],{'u':('UnwrapMesh',{'mesh':'@0','segmenter':'pec','resolution':256,'padding':1,'weld_distance':0.0}),'t':('RenderUVAtlas',{'mesh':['u',0],'resolution':256})},[('t',0,'uv_un')]): Image.fromarray((np.kron(img('uv_un')[0],np.ones((3,3,1)))*255).round().astype('uint8')).save('uv2.png')
    j,b=glb('../../comfyui-ref/output/meshprobe/applied_00001_.glb'); i=np.fromfile('in/tex.raw','<f4').reshape(8,8,3)
    v=j['bufferViews'][j['images'][j['textures'][0]['source']]['bufferView']]; o=v.get('byteOffset',0); p=np.array(Image.open(io.BytesIO(bytes(b[o:o+v['byteLength']]))).convert('RGB')).astype(int); print('saved picture: differs from rounded',np.abs(p-np.round(i*255)).max(),'| from cut off',np.abs(p-np.floor(i*255)).max())
