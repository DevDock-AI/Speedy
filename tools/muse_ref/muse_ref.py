"""Muse Glimmer 1.5 INT4: reference on the CPU. Written from the published model code (Apache-2.0, Hugging Face transformers, muse_glimmer),
the model's config, qat_quantization_spec.json and packed_quant_config.json; the drafter from the published DFlash-2 description and model code (MIT, Z Lab).
Weights stay mapped files. mode: act8 (INT8 inputs of every linear layer, as trained) and kv4 (4-bit K/V in the global layers), each on or off."""
import ctypes, json, math, mmap, os, struct
import numpy as np, torch
import torch.nn.functional as F
M = os.environ['MUSE_DIR'] + '/'; HERE = os.path.dirname(os.path.abspath(__file__))
L = ctypes.CDLL(os.environ.get('MUSE_REF_LIB', HERE + '/libmuse_ref.so'))
P = ctypes.c_void_p; I = ctypes.c_int
L.lin8.argtypes = L.linf.argtypes = [P, P, P, I, I, P, I, P]; L.noise.argtypes = [ctypes.c_uint64, I, P, I, P]
class Files:
    def __init__(s, d):
        s.t = {}
        for f in sorted(os.listdir(d)):
            if not f.endswith('.safetensors'): continue
            fd = open(d + '/' + f, 'rb'); mm = np.memmap(fd, np.uint8, 'r'); n = struct.unpack('<Q', mm[:8].tobytes())[0]; h = json.loads(mm[8:8 + n].tobytes())
            for k, v in h.items():
                if k != '__metadata__': s.t[k] = (mm[8 + n + v['data_offsets'][0]:8 + n + v['data_offsets'][1]], v['dtype'], v['shape'])
    def bf16(s, k):
        b, d, sh = s.t[k]; assert d == 'BF16', (k, d)
        return torch.from_numpy(np.array(b)).view(torch.bfloat16).view(sh).float()
class Q4:
    def __init__(s, f, name):
        (s.w, d, sh), (s.s, d1, s1), (s.o, d2, s2) = (f.t[name + x] for x in ('.weight_packed', '.weight_scale', '.weight_offset'))
        assert (d, d1, d2) == ('U8', 'F16', 'F16'); s.N, s.K = sh[0], sh[1] * 2; assert s1 == s2 == [s.N, s.K // 256], name
    def __call__(s, x, act8=False):
        x = x.contiguous(); assert x.dtype == torch.float32 and x.shape[-1] == s.K, (x.shape, s.K); m = x.numel() // s.K; y = torch.empty(m, s.N)
        (L.lin8 if act8 else L.linf)(s.w.ctypes.data, s.s.ctypes.data, s.o.ctypes.data, s.N, s.K, x.data_ptr(), m, y.data_ptr()); return y.view(*x.shape[:-1], s.N)
    def rows(s, ids):   # weights of some rows, unpacked: (code + offset) * scale
        ids = np.asarray(ids); w = np.asarray(s.w).reshape(s.N, -1)[ids]; q = np.stack([w & 15, w >> 4], -1).reshape(len(ids), -1, 256).astype(np.float32)
        sc, of = (np.frombuffer(a, np.float16).reshape(s.N, -1)[ids].astype(np.float32)[..., None] for a in (s.s, s.o))
        return torch.from_numpy(((q + of) * sc).reshape(len(ids), s.K))
def rms(x, eps, w=None): x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps); return x if w is None else x * w
def rot(x): h = x.shape[-1] // 2; return torch.cat((-x[..., h:], x[..., :h]), -1)
def rope(x, pos, theta):   # x [..., heads, 128], pos: shape of x without its last two
    a = pos[..., None].float() * (1.0 / theta ** (torch.arange(0, 128, 2, dtype=torch.float) / 128)); a = torch.cat((a, a), -1)[..., None, :]; return x * a.cos() + rot(x) * a.sin()
def fp16(x): return x.to(torch.float16).float()
def q4kv(x):               # groups of 32: codes, scale, offset -> the values that the 4-bit cache gives back
    g = x.reshape(*x.shape[:-1], -1, 32); lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    sc = fp16(torch.where(hi - lo > 0, hi - lo, hi.abs()).div(15).clamp_min(2 ** -24)); of = fp16(lo / sc); return ((torch.round(g / sc - of).clamp(0, 15) + of) * sc).reshape(x.shape)
class Muse:
    def __init__(s, act8=True, kv4=True, layers=None):
        s.f = Files(M + 'INT4'); s.c = json.load(open(M + 'INT4/config.json'))['text_config']; s.act8, s.kv4 = act8, kv4; s.nl = layers or s.c['num_hidden_layers']; p = 'model.language_model.'
        s.emb, s.head, s.norm = Q4(s.f, p + 'embed_tokens'), Q4(s.f, 'lm_head'), s.f.bf16(p + 'norm.weight'); s.L = []
        for i in range(s.nl):
            q = f'{p}layers.{i}.'; s.L.append({**{k: Q4(s.f, q + 'self_attn.' + k + '_proj') for k in ('q', 'k', 'v', 'gate', 'o')}, **{'m' + k: Q4(s.f, q + 'mlp.' + k + '_proj') for k in ('gate', 'up', 'down')},
                **{k: 1 + s.f.bf16(q + v + '_layernorm.weight') for k, v in (('n1', 'input'), ('n2', 'post_attention'), ('n3', 'pre_feedforward'), ('n4', 'post_feedforward'))}})
    def cache(s, seats, cap): return [torch.zeros(2, seats, 2, cap, 128) for _ in range(s.nl)]   # [k/v][seat][head][position]
    @torch.no_grad()
    def forward(s, kv, seats, ids, pos, taps=(), hook=None):
        """ids, pos [n][m]: m new positions of each of n seats, after what the seat's cache holds. Returns the final hidden rows [n][m][H] and the taps."""
        c = s.c; ids, pos = torch.as_tensor(ids), torch.as_tensor(pos); n, m = ids.shape; seats = torch.as_tensor(seats); e, pe = c['rms_norm_eps'], c['post_norm_eps']; a8 = s.act8
        x = rms(s.emb.rows(ids.reshape(-1).numpy()), e).view(n, m, -1); T = int(pos.max()) + 1; kp = torch.arange(T); out = []
        causal = kp <= pos[..., None]; local = causal & (pos[..., None] - kp < c['sliding_window'])                          # [n][m][T]
        for i, l in enumerate(s.L):
            loc = c['layer_types'][i] == 'sliding_attention'; h = rms(x, e, l['n1'])
            q, k, v = (l[t](h, a8).view(n, m, -1, 128) for t in 'qkv'); q = rms(q, e) * c['qk_scale_factor']; k = rms(k, e)
            th = c['layer_rope_theta'][i]; assert bool(th) == loc
            if th: q, k = rope(q, pos, th), rope(k, pos, th); k, v = (t.to(torch.bfloat16).float() for t in (k, v)) if s.kv4 else (k, v)
            elif s.kv4: k, v = q4kv(k), q4kv(v)
            for j in range(n): kv[i][0, seats[j], :, pos[j]] = k[j].transpose(0, 1); kv[i][1, seats[j], :, pos[j]] = v[j].transpose(0, 1)
            t0 = max(0, int(pos.min()) - c['sliding_window'] + 1) if loc else 0
            if n == kv[i].shape[1] and torch.equal(seats, torch.arange(n)): K, V = kv[i][0, :, :, t0:T], kv[i][1, :, :, t0:T]
            else: K, V = kv[i][0, seats][:, :, t0:T], kv[i][1, seats][:, :, t0:T]
            q = q.view(n, m, 2, 16, 128).permute(0, 2, 1, 3, 4).reshape(n, 2, m * 16, 128)                                    # head h uses K/V head h // 16
            w = torch.matmul(q, K.transpose(-1, -2)) / math.sqrt(128); mk = (local if loc else causal)[:, None, :, None, t0:].expand(n, 1, m, 16, T - t0).reshape(n, 1, m * 16, T - t0)
            y = torch.matmul(torch.softmax(w.masked_fill(~mk, -math.inf), -1), V).view(n, 2, m, 16, 128).permute(0, 2, 1, 3, 4).reshape(n, m, 4096)
            x = x + rms(l['o'](y * torch.sigmoid(l['gate'](h, a8)), a8), pe, l['n2']); h = rms(x, e, l['n3'])
            x = x + rms(l['mdown'](F.silu(l['mgate'](h, a8)) * l['mup'](h, a8), a8), pe, l['n4'])
            if i in taps: out.append(x.clone())
            if hook: hook(i, x)
        return rms(x, e, s.norm), (torch.cat(out, -1) if out else None)
    def logits(s, h): t = s.c['final_logit_softcapping']; return t * torch.tanh(s.head(h, s.act8) * s.c['output_multiplier'] / t)
class Drafter:
    def __init__(s, model):
        f = s.f = Files(M + 'INT4-assistant'); s.m = model; c = s.c = json.load(open(M + 'INT4-assistant/config.json')); d = s.d = c['dflash_config']; s.taps = d['target_layer_ids']; assert not c['is_causal']
        s.fc, s.hn, s.norm = Q4(f, 'fc'), f.bf16('hidden_norm.weight'), f.bf16('norm.weight'); s.sel, s.pre, s.suc = (f.bf16('candidate_selector.' + k) for k in ('hidden_projection.weight', 'predecessor_codebook', 'successor_codebook')); s.L = []
        for i in range(c['num_hidden_layers']):
            q = f'layers.{i}.'; s.L.append({**{k: Q4(f, q + 'self_attn.' + k + '_proj') for k in 'qkvo'}, **{'m' + k: Q4(f, q + 'mlp.' + k + '_proj') for k in ('gate', 'up', 'down')}, 'n1': f.bf16(q + 'input_layernorm.weight'), 'n2': f.bf16(q + 'post_attention_layernorm.weight'),
                'qn': f.bf16(q + 'self_attn.q_norm.weight'), 'kn': f.bf16(q + 'self_attn.k_norm.weight'), **{a + b: f.bf16(q + a + '_conv.' + t) for a in ('attention', 'mlp') for b, t in (('_b', 'base_kernel'), ('_k', 'kernel_projection.weight'))}})
    @torch.no_grad()
    def context(s, taps, pos):   # taps [T][5H] of the positions pos -> K and V of every layer, [T][8][128]
        e = s.c['rms_norm_eps']; out = [[], []] if False else []
        h = torch.cat([rms(s.fc(t), e, s.hn) for t in taps.split(64)]); th = s.c['rope_parameters']['rope_theta']
        for l in s.L: out.append((rope(rms(l['k'](h).view(-1, 8, 128), e, l['kn']), pos, th), l['v'](h).view(-1, 8, 128)))
        return out
    def conv(s, x, dyn, base):   # y[t] = sum over o of (base[o] + dyn[t][o][group]) * x[t - o]; blocks [n][B][H]
        y = 0
        for o in range(2): v = x if o == 0 else F.pad(x[:, :-1], (0, 0, 1, 0)); y = y + (base[o] + dyn[:, :, o].repeat_interleave(s.d['conv_group_size'], -1)) * v
        return y
    @torch.no_grad()
    def hidden(s, ctx, starts, anchors, B):
        """n blocks: anchor at position start, B - 1 masks after it; ctx: per block the (K, V) lists of its chat, all positions; positions below start count."""
        n = len(starts); e = s.c['rms_norm_eps']; W = s.c['sliding_window']; ids = np.full((n, B), s.d['mask_token_id']); ids[:, 0] = anchors; x = s.m.emb.rows(ids.reshape(-1)).view(n, B, -1); pos = torch.as_tensor(starts)[:, None] + torch.arange(B); th = s.c['rope_parameters']['rope_theta']
        for i, l in enumerate(s.L):
            h = rms(x, e, l['n1']); dy = F.linear(h, l['attention_k']).view(n, B, 2, 2, -1); h = s.conv(h, dy[:, :, 0], l['attention_b'][0])
            q, k, v = (l[t](h).view(n, B, -1, 128) for t in 'qkv'); q = rope(rms(q, e, l['qn']), pos, th); k = rope(rms(k, e, l['kn']), pos, th); a = []
            for j in range(n):
                p0 = starts[j]; t0 = max(0, p0 - W + 1); K = torch.cat((ctx[j][i][0][t0:p0], k[j])); V = torch.cat((ctx[j][i][1][t0:p0], v[j])); kp = torch.arange(t0, p0 + B)
                w = torch.einsum('bhgd,thd->hgbt', q[j].view(B, 8, 4, 128), K) / math.sqrt(128); w = w.masked_fill(((pos[j][:, None] - kp).abs() >= W), -math.inf); a.append(torch.einsum('hgbt,thd->bhgd', torch.softmax(w, -1), V).reshape(B, -1))
            x = x + s.conv(l['o'](torch.stack(a)), dy[:, :, 1], l['attention_b'][1]); h = rms(x, e, l['n2']); dy = F.linear(h, l['mlp_k']).view(n, B, 2, 2, -1); h = s.conv(h, dy[:, :, 0], l['mlp_b'][0])
            x = x + s.conv(l['mdown'](F.silu(l['mgate'](h)) * l['mup'](h)), dy[:, :, 1], l['mlp_b'][1])
        return rms(x, e, s.norm)
    def candidates(s, h):        # h [..][H] (rows after the anchor) -> 16 ids, their scores without the predecessor, the 256 values of the selector
        z, ids = torch.topk(s.m.head(h), s.d['selector_top_k'], -1); return ids, z, F.linear(h, s.sel)
    def scores(s, ids, z, g, prev): return z + (s.pre[prev] * g * s.suc[ids]).sum(-1)   # of one position after the token prev
def noise(seed, pos, ids):
    a = np.ascontiguousarray(ids, np.int32); o = np.empty(len(a), np.float32); L.noise(seed, pos, a.ctypes.data, len(a), o.ctypes.data); return torch.from_numpy(o)
def rule(z, seed, pos, T=1.0, top_k=64, top_p=0.95):
    """The sampling rule: best of logit / T + noise over the kept set. Returns token, kept ids, their probabilities."""
    if T <= 0: t = int(z.argmax()); return t, torch.tensor([t]), torch.ones(1)
    v, i = torch.topk(z / T, top_k); p = torch.softmax(v.double(), -1); n = int((p.cumsum(-1) - p < top_p).sum()); i, v, p = i[:n], v[:n], p[:n]; return int(i[(v + noise(seed, pos, i)).argmax()]), i, (p / p.sum()).float()
