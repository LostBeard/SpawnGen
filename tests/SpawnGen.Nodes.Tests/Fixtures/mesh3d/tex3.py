from tex2 import *
T=[(31,119,180),(174,199,232),(255,127,14),(255,187,120),(44,160,44),(152,223,138),(214,39,40),(255,152,150),(148,103,189),(197,176,213),(140,86,75),(196,156,148),(227,119,194),(247,182,210),(127,127,127),(199,199,199),(188,189,34),(219,219,141),(23,190,207),(158,218,229)]
def at(n,u,v): a=(img(n)[0]*255).round().astype(int); s=a.shape[0]; c=tuple(a[int(v*s),int(u*s)]); return T.index(c) if c in T else c
if __name__=='__main__':
    print('q12, colour number by piece:',[at('uv_q12',i%4/4+.125,i//4/4+.125) for i in range(12)]); print('q1:',at('uv_q1',.2,.2),at('uv_q1',.6,.6),at('uv_q1',.87,.2))
    # sizes growing with the number; two with the same UVs; 24 pieces for the end of the list
    q=[(i%4/4+.03,i//4/4+.03,i%4/4+.05+.015*i,i//4/4+.05+.015*i) for i in range(12)]; write('q3.glb',q)
    if go('q3',['q3.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':256})},[('t',0,'uv_q3')]): print('growing pieces:',[at('uv_q3',(a+c)/2,(b+d)/2) for a,b,c,d in q])
    q=[(.6,.6,.7,.7),(.1,.1,.3,.3),(.1,.1,.3,.3),(.4,.4,.55,.55)]; write('q4.glb',q)
    if go('q4',['q4.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':256})},[('t',0,'uv_q4')]): print('two with the same UVs (2nd, 3rd):',[at('uv_q4',(a+c)/2,(b+d)/2) for a,b,c,d in q])
    q=[(i%6/6+.01,i//6/6+.01,i%6/6+.03+.004*(24-i),i//6/6+.03+.004*(24-i)) for i in range(24)]; write('q5.glb',q)
    if go('q5',['q5.glb'],{'t':('RenderUVAtlas',{'mesh':'@0','resolution':256})},[('t',0,'uv_q5')]): print('24 shrinking pieces:',[at('uv_q5',(a+c)/2,(b+d)/2) for a,b,c,d in q])
    k=np.arange(256,dtype='f4')/np.float32(255); print('8 bit values that a second saving by cutting off changes:',int((np.floor(k*np.float32(255))!=np.arange(256)).sum()))
