import sys,time,json,numpy as np,torch; torch.set_num_threads(8)
from muse_ref import *
from tokenizers import Tokenizer
# 1 kernel against the definition
m=Muse(); w=m.L[3]['mdown']; x=torch.randn(5,w.K)*torch.tensor([1,.1,30,3e-3,1.])[:,None]; ids=np.arange(0,w.N,37); W=w.rows(ids).double()
print('linf max rel err',float(((w(x)[:,ids]-(x.double()@W.T)).abs()/(x.double()@W.T).pow(2).mean().sqrt()).max()))
sc=fp16((x.abs().amax(-1,keepdim=True)/127).clamp_min(2**-24)); xq=torch.round(x/sc).clamp(-127,127).double()*sc.double(); r=xq@W.T; print('lin8 max rel err',float(((w(x,True)[:,ids]-r).abs()/r.pow(2).mean(-1,keepdim=True).sqrt()).max()))
# 2 plain mode against the published class, 5 layers (4 local + 1 global kinds), past the window
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
c=MuseGlimmerConfig.from_pretrained(M+'INT4').text_config; c.num_hidden_layers=4; c.layer_types=c.layer_types[:4]; c.layer_rope_theta=c.layer_rope_theta[:4]; c._attn_implementation='eager'
with torch.device('meta'): hf=MuseGlimmerTextModel(c)
f=m.f; sd={}
for k in hf.state_dict():
    b='model.language_model.'+k
    sd[k]=f.bf16(b) if b in f.t else (Q4(f,b[:-7]).rows(np.arange(Q4(f,b[:-7]).N)) if 'embed' not in k else torch.zeros(1))
sd.pop('embed_tokens.weight'); hf.load_state_dict(sd,assign=True,strict=False)
hf.rotary_emb=type(hf.rotary_emb)(c); T=2300; ids=np.random.default_rng(1).integers(0,199000,T)
e=rms(m.emb.rows(ids),1e-5)[None]
with torch.no_grad(): a=hf(inputs_embeds=e,use_cache=False).last_hidden_state[0]
p=Muse(False,False,4); kv=p.cache(1,T); parts=[]
for s0 in range(0,T,900): s1=min(T,s0+900); parts.append(p.forward(kv,[0],ids[None,s0:s1],np.arange(s0,s1)[None])[0][0])
b=torch.cat(parts); d=(a-b).norm(dim=-1)/a.norm(dim=-1); print('published class, 4 layers, 2300 positions: worst row rel L2 %.2e, mean %.2e'%(d.max(),d.mean()))
