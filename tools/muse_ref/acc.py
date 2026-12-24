"""acc.py NAME B...: drafts for the texts of out/NAME.pt. A chat is walked as the engine would: draft B - 1 tokens after the last token, count those that equal the text, go on after them.
The text was drawn by the sampling rule with noise(seed, position, token), so 'equals the text' is 'equals the rule's token'. Three ways to choose a draft from the 16 candidates:
 noise: best of score / T + the same noise; noisep: that, after top-p 0.95 over the candidates; best: highest score. reject: expected length with the usual accept / reject test, from the probabilities along the text."""
import sys,time,torch; torch.set_num_threads(8)
from muse_ref import *; from tokenizers import Tokenizer
name=sys.argv[1]; D=torch.load(f'out/{name}.pt'); T=D['temp']; m=Muse(layers=0); d=Drafter(m); tk=Tokenizer.from_file(M+'INT4/tokenizer.json'); S0,MSG=tk.token_to_id('<|start|>'),tk.token_to_id('<|message|>')
CAP=int(os.environ.get('CAP','100000')); D['toks']=[t[:D['np'][j]+CAP] for j,t in enumerate(D['toks'])]; D['taps']=[t[:len(D['toks'][j])] for j,t in enumerate(D['taps'])]; n=len(D['toks']); ctx=[]; seg=[]
for j in range(n):
    t=D['taps'][j].float(); ctx.append(d.context(t,torch.arange(len(t)))); s=[]; hd=[]; inh=True; cur='header'
    for x in D['toks'][j][D['np'][j]:]:
        if x==S0: inh,hd=True,[]
        if inh:
            s.append('header'); hd.append(x)
            if x==MSG: inh=False; h=tk.decode(hd,skip_special_tokens=False); cur='thinking' if 'to=self' in h else 'answer' if 'to=user' in h or 'to=commentary' in h else 'call'
        else: s.append(cur)
    seg.append(s)
print('context done',flush=True); WAYS=os.environ.get('WAYS','noise,best').split(',') if T>0 else ['best']
for B in map(int,sys.argv[2:]):
    rec=[]; pos={(j,w):D['np'][j] for j in range(n) for w in WAYS}; memo={}; t0=time.time()
    def need(): return sorted({(j,p) for (j,w),p in pos.items() if p+1<len(D['toks'][j]) and (j,p) not in memo})
    while True:
        q=need()[:32]
        if q:
            h=d.hidden([ctx[j] for j,_ in q],[p for _,p in q],[D['toks'][j][p] for j,p in q],B); ids,z,g=d.candidates(h[:,1:])
            for a,k in enumerate(q): memo[k]=(ids[a],z[a],g[a])
        mv=False
        for (j,w),p in list(pos.items()):
            if (j,p) not in memo or p+1>=len(D['toks'][j]): continue
            mv=True; ids,z,g=memo[j,p]; tx=D['toks'][j]; prev=tx[p]; a=0; nd=min(B-1,len(tx)-1-p)
            for k in range(nd):
                sc=d.scores(ids[k],z[k],g[k],prev); v=sc
                if w!='best':
                    v=sc/T
                    if w=='noisep': o=v.argsort(descending=True); pr=torch.softmax(v[o],-1); v=v.clone(); v[o[(pr.cumsum(-1)-pr)>=.95]]=-math.inf
                    v=v+noise(D['seed'][j],p+k+1,ids[k])
                prev=int(ids[k][v.argmax()])
                if prev!=tx[p+k+1]: break
                a+=1
            e=0.
            if w=='noise':   # expected length of accept / reject along the text
                c=1.; pv=tx[p]
                for k in range(nd):
                    qq=torch.softmax(d.scores(ids[k],z[k],g[k],pv)/T,-1); ki,kp=D['kept'][j][p+k+1-D['np'][j]]; mp=dict(zip(ki.tolist(),kp.tolist())); c*=sum(min(float(x),mp.get(int(i),0.)) for i,x in zip(ids[k],qq)); e+=c; pv=tx[p+k+1]
            rec.append((j,w,p,a,nd,e,seg[j][p+1-D['np'][j]])); pos[j,w]=p+a+1
        if not q and not mv: break
    torch.save(rec,f'out/{name}.acc{B}.pt')
    for w in WAYS:
        r=[x for x in rec if x[1]==w and x[4]>0]; A=np.array([x[3] for x in r],float); J=np.array([x[0] for x in r]); rng=np.random.default_rng(0); per=[(A[J==j].sum(),(J==j).sum()) for j in range(n) if (J==j).any()]; per=np.array(per); bs=[(lambda s:s[:,0].sum()/s[:,1].sum())(per[rng.integers(0,len(per),len(per))]) for _ in range(2000)]
        f=lambda c:'%.2f (%d)'%(np.mean([x[3] for x in r if c(x)] or [float('nan')]),sum(c(x) for x in r))
        print(f'{name} B={B} {w}: extra per pass {A.mean():.2f}, 95% {np.percentile(bs,2.5):.2f}-{np.percentile(bs,97.5):.2f}, sd {A.std():.2f}, {len(A)} passes, {int(A.sum()+len(A))} tokens, zero {np.mean(A==0):.0%} |',' '.join(k+' '+f(lambda x:D['req'][x[0]][0]==k) for k in ('code','tool','prose')),'|',' '.join(k+' '+f(lambda x:x[6]==k) for k in ('thinking','answer','call')),'| per chat',' '.join('%.2f'%(a/b) for a,b in per),*(['| accept/reject expected %.2f'%np.mean([x[5] for x in r])] if w=='noise' else []),flush=True)
    print('B',B,'%.0f s'%(time.time()-t0),flush=True)
