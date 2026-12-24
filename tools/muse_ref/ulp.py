import torch; torch.set_num_threads(8)
from muse_ref import *; from safetensors.torch import load_file
ids=load_file(os.environ.get('MUSE_DUMPS','dumps')+'/dump_tool.safetensors')['ids'].tolist(); T=len(ids); m=Muse(); g=torch.Generator().manual_seed(1)
def run(eps):
    xs=[]
    def hook(i,x):
        if i==0 and eps: x.mul_(1+eps*torch.randn(x.shape,generator=g))
        xs.append(x[0].clone())
    return xs,m.logits(m.forward(m.cache(1,T),[0],[ids],[list(range(T))],hook=hook)[0][0])
for name,a8,k4 in (('plain',0,0),('int8+kv4',1,1)):
    m.act8,m.kv4=bool(a8),bool(k4); A,za=run(0); B,zb=run(1e-7); la,lb=torch.log_softmax(za,-1),torch.log_softmax(zb,-1)
    print(name,'one piece, 1e-7 noise after layer 0:',' '.join('%d:%.0e'%(i,((A[i]-B[i]).norm(dim=-1)/A[i].norm(dim=-1)).mean()) for i in (0,1,2,3,5,10,20,30,40,51)),'max logit %.2g KL %.4f same best %.1f%%'%((za-zb).abs().max(),(la.exp()*(la-lb)).sum(-1).mean(),100*(za.argmax(-1)==zb.argmax(-1)).float().mean()),flush=True)
