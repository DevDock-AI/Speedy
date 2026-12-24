"""dump_drafter.py NAME CHAT N OUT.safetensors: the drafter's values behind the first N tokens of a chat of out/NAME.pt, for speedy-muse-check drafter. A8=1: INT8 inputs, as the engine has them."""
import sys, torch; torch.set_num_threads(8)
from muse_ref import *; from safetensors.torch import save_file
if os.environ.get('A8', '1') == '1':
    f = Q4.__call__; Q4.__call__ = lambda s, x, a8=True: f(s, x, a8)
name, j, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; D = torch.load(f'out/{name}.pt'); m = Muse(layers=0); d = Drafter(m); t = D['taps'][j][:n].float(); toks = D['toks'][j]; ctx = d.context(t, torch.arange(n)); B = 8
at = [n, n - 1, n // 2, n // 3, 40, 5]; h = d.hidden([ctx] * len(at), at, [toks[p] for p in at], B); H = h.shape[-1]
save_file({'taps': t.view(n, 5, H).transpose(0, 1).contiguous(), 'z': torch.stack([m.head(x, True) for x in h]), 'g': F.linear(h, d.sel).contiguous(), 'blocks': torch.tensor([[p, toks[p]] for p in at])}, out)
