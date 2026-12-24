"""W0 dumps for the checks on the cards: out/dump_{short,window,tool}.safetensors: ids, x.L (fp32 output of layer L, the last KEEP positions), k.L / v.L (as the cache gives them back, bf16), h (final hidden rows), logits of the last 8."""
import torch,sys; torch.set_num_threads(8)
from muse_ref import *; from prompts import P,PY; from safetensors.torch import save_file; from transformers import AutoTokenizer
tk=AutoTokenizer.from_pretrained(M+'INT4'); m=Muse(); OUT=os.environ.get('MUSE_DUMPS','dumps'); os.makedirs(OUT,exist_ok=True)
enc=lambda ms,tl=None:tk.apply_chat_template(ms,tools=tl,add_generation_prompt=True,tokenize=True,return_dict=False,current_date='2026-12-22')
text=open(HERE+'/muse_ref.py').read(); long=tk.encode(text+text,add_special_tokens=False)
for name,ids in (('short',tk.encode('<|begin_of_text|>'+PY[:150])[:40]),('tool',enc(P[6][2],P[6][3])[-300:]),('window',([200000]+long)[:2600])):
    T=len(ids); d={'ids':torch.tensor(ids)}; keep=T if T<=300 else 128; kv=m.cache(1,T); xs={}
    def hook(i,x): xs.setdefault(i,[]).append(x[0].clone())
    hs=[m.forward(kv,[0],[ids[s:s+512]],[list(range(s,min(T,s+512)))],hook=hook)[0][0] for s in range(0,T,512)]; h=torch.cat(hs)
    for i in xs: d[f'x.{i}']=torch.cat(xs[i])[-keep:].clone()
    for i in range(m.nl): d[f'k.{i}'],d[f'v.{i}']=(kv[i][j,0].to(torch.bfloat16 if i%4!=3 else torch.float32).clone() for j in (0,1))
    z=m.logits(h[-8:]); d['h']=h[-keep:].clone(); d['logits']=z; save_file(d,f'{OUT}/dump_{name}.safetensors'); print(name,T,'best next',repr(tk.decode([int(z[-1].argmax())])),flush=True)
