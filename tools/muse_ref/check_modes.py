"""W0: the INT8 and 4-bit paths against the spec's formulas written out a second time in fp64 / plain torch, the sampling rule against the softmax, the three modes against each other."""
import torch,sys; torch.set_num_threads(8)
from muse_ref import *; from prompts import P; from transformers import AutoTokenizer
rng=torch.Generator().manual_seed(5); half=lambda x:x.to(torch.float16).double()
def spec_kv(x):   # kv_cache.formula
    g=x.double().unflatten(-1,(-1,32)); low,high=g.amin(-1),g.amax(-1); span=torch.where(high-low>0,high-low,high.abs()); scale=half(torch.clamp(span/15.0,min=2**-24)); offset=half(low/scale)
    q=torch.round(g/scale[...,None]-offset[...,None]).clamp(0,15); return ((q+offset[...,None])*scale[...,None]).flatten(-2)
x=torch.randn(4000,2,128,generator=rng)*torch.logspace(-3,1,4000)[:,None,None]; x[0]=0; x[1]=.7; x[2,0,:32]=-3.; a,b=q4kv(x).double(),spec_kv(x)
print('4-bit K/V against the formula: values that differ by over 1e-6 of the group: %d of %d'%(((a-b).abs()>1e-6*x.abs().amax(-1,keepdim=True)).sum(),x.numel()))
m=Muse(); w=m.L[20]['mgate']; W=w.rows(np.arange(w.N)); X=torch.randn(6,w.K,generator=rng)**3; X[1]=0; X[2,0]=500
amax=X.double().abs().amax(-1,keepdim=True); s=half(torch.clamp(amax/127.0,min=2**-24)); q=torch.round(X.double()/s).clamp(-127,127); y=(q*s)@W.double().T; z=w(X,True).double(); n=y.norm(dim=-1).clamp_min(1e-9)
print('INT8 inputs against the formula, whole MLP matrix: rel L2 %.1e; the weights rounded to bf16 first: %.1e; INT8 against fp32 inputs: %.1e'%(((z-y).norm(dim=-1)/n).max(),(((q*s)@W.to(torch.bfloat16).double().T-y).norm(dim=-1)/n).max(),((w(X).double()-y).norm(dim=-1)/n)[[0,3,4,5]].mean()))
z=torch.full((202048,),-9.); z[[5,99,1234,70000,200000]]=torch.tensor([2.,1.5,1.,0.,-1.]); N=40000; c={}
for k in range(N): t,i,p=rule(z,77,k); c[t]=c.get(t,0)+1
t,i,p=rule(z,77,0); print('sampling rule, %d draws: chi2 %.1f for %d kept tokens (99.9%% limit for 3-4 free: 16-18)'%(N,sum((c.get(int(a),0)-N*float(b))**2/(N*float(b)) for a,b in zip(i,p)),len(i)))
tk=AutoTokenizer.from_pretrained(M+'INT4'); ms=P[4]; ids=tk.apply_chat_template(P[6][2],tools=None,add_generation_prompt=True,tokenize=True,return_dict=False,current_date='2026-12-22')[-300:]; T=len(ids); R={}
for name,a8,k4 in (('plain',0,0),('int8',1,0),('int8+kv4',1,1)):
    m.act8,m.kv4=bool(a8),bool(k4); kv=m.cache(1,T); h,_=m.forward(kv,[0],[ids],[list(range(T))]); R[name]=m.logits(h[0])
lp={k:torch.log_softmax(v,-1) for k,v in R.items()}; tg=torch.tensor(ids[1:])
for k in R: print('%-9s loss of the prompt text %.3f, same best token as plain %.1f%%, KL to plain %.4f'%(k,-lp[k][:-1].gather(1,tg[:,None]).mean(),100*(R[k].argmax(-1)==R['plain'].argmax(-1)).float().mean(),(lp['plain'].exp()*(lp['plain']-lp[k])).sum(-1).mean()))
m.act8=m.kv4=True; kv=m.cache(1,T); parts=[m.forward(kv,[0],[ids[s:e]],[list(range(s,e))])[0][0] for s,e in ((0,64),(64,65),(65,200),(200,T))]; z=m.logits(torch.cat(parts)); print('other pieces, same numbers: max |logit difference| %.1e'%(z-R['int8+kv4']).abs().max())
