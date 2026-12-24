"""gen.py NAME MAXTOK TEMP EFFORT CAP act8 kv4: writes out/NAME.pt (tokens, taps, probabilities of the kept set) for the requests of prompts.py, all chats in one batch, seed 1000 + number."""
import sys,time,json,torch,jinja2; torch.set_num_threads(8)
from muse_ref import *; from prompts import *; from tokenizers import Tokenizer
name,N,TEMP,EFF,CAP=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4],int(sys.argv[5]); a8,k4=(sys.argv[6:8]+['1','1'])[:2]
from transformers import AutoTokenizer; ht=AutoTokenizer.from_pretrained(M+'INT4'); tk=Tokenizer.from_file(M+'INT4/tokenizer.json')
m=Muse(a8=='1',k4=='1'); TAPS=[1,13,25,37,49]
R=[('qa','q%d'%i,u(q),None) for i,(q,_) in enumerate(Q)] if name.startswith('qa') else P
pr=[]
for _,_,ms,tl in R:
    s=ht.apply_chat_template(ms,tools=tl,add_generation_prompt=True,tokenize=False,reasoning_effort=EFF,current_date='2026-12-22'); pr.append(tk.encode(s,add_special_tokens=False).ids)
n=len(pr); print('prompt tokens',[len(p) for p in pr],flush=True); kv=m.cache(n,max(map(len,pr))+N+2); toks=[list(p) for p in pr]; taps=[[] for _ in pr]; kept=[[] for _ in pr]; done=[False]*n; EOS={200001,200008}
def mem(): return int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1])/1e6
t0=time.time()
def pick(j,z):
    t,i,p=rule(z,1000+j,len(toks[j]),TEMP); kept[j].append((i,p)); toks[j].append(t); done[j]=t in EOS
for j,p in enumerate(pr):
    for s in range(0,len(p),512):
        x=p[s:s+512]; h,tp=m.forward(kv,[j],[x],[list(range(s,s+len(x)))],TAPS); taps[j].append(tp[0].half() if False else tp[0].to(torch.bfloat16))
    pick(j,m.logits(h[0,-1:])[0])
print('prompts read in %.0f s, %.0f GB available'%(time.time()-t0,mem()),flush=True); t1=time.time()
for st in range(1,N):
    act=[j for j in range(n) if not done[j]]
    if not act: break
    h,tp=m.forward(kv,act,[[toks[j][-1]] for j in act],[[len(toks[j])-1] for j in act],TAPS); z=m.logits(h[:,0])
    for a,j in enumerate(act): taps[j].append(tp[a].to(torch.bfloat16)); pick(j,z[a])
    if st%100==0:
        print(st,len(act),'%.2f s per step, %.0f GB available'%((time.time()-t1)/st,mem()),flush=True)
        if mem()<15: print('STOP memory'); break
torch.save({'req':[(a,b) for a,b,_,_ in R],'np':[len(p) for p in pr],'toks':toks,'taps':[torch.cat(t) for t in taps],'kept':kept,'temp':TEMP,'seed':[1000+j for j in range(n)]},f'out/{name}.pt')
for j in range(n): print('=====',R[j][1],'prompt',len(pr[j]),'new',len(toks[j])-len(pr[j]),'done',done[j]); print(tk.decode(toks[j][len(pr[j]):],skip_special_tokens=False))
if name.startswith('qa'): print('RIGHT',sum(w in tk.decode(toks[j][len(pr[j]):]).split('to=user')[-1] for j,(_,w) in enumerate(Q)),'of',n)
