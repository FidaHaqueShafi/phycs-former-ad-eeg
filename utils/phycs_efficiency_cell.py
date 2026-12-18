import numpy as np, time, json, torch, torch.nn as nn, torch.nn.functional as F
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"; AMP = DEVICE == "cuda"
CFG = dict(d=64, heads=4, depth=3, drop=0.1)   # tuned PhyCS-Former (same as notebook 05/06)
FREQS = torch.arange(1, 46, dtype=torch.float32)       # 45 bins, 1..45 Hz
NF = len(FREQS)
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 46)]

def token_spectra(x, patch):
    """x: (B, C, T) -> logP (B,C,P,NF), periodic (B,C,P,NF), aper (B,C,P,2) [offset, slope]. Always float32."""
    with torch.autocast(DEVICE, enabled=False):
        x = x.float()
        B, C, T = x.shape
        xp = x.reshape(B, C, T // patch, patch)
        win = torch.hann_window(patch, device=x.device)
        P = torch.fft.rfft((xp - xp.mean(-1, keepdim=True)) * win, dim=-1).abs() ** 2
        logP = torch.log10(P[..., 1:NF + 1] + 1e-6)
        lf = torch.log10(FREQS.to(x.device)); lfc = lf - lf.mean()
        slope = (logP * lfc).sum(-1) / (lfc ** 2).sum()
        offset = logP.mean(-1) - slope * lf.mean()
        periodic = logP - (offset[..., None] + slope[..., None] * lf)
    return logP, periodic, torch.stack([offset, slope], -1)

def physio_descriptor(periodic, aper):
    """Per-window physiological fingerprint: periodic band power per channel + aperiodic slope per channel."""
    pm = periodic.mean(2)                                   # average over tokens: (B, C, NF)
    bands = torch.stack([pm[..., lo - 1:hi - 1].mean(-1) for lo, hi in BANDS], -1)   # (B, C, 5)
    desc = torch.cat([bands.flatten(1), aper[..., 1].mean(2)], 1)
    return (desc - desc.mean(0)) / (desc.std(0) + 1e-6)
CH = ["Fp1", "F3", "C3", "P3", "O1", "Fp2", "F4", "C4", "P4", "O2", "F7", "T3", "T5", "F8", "T4", "T6", "Fz", "Cz", "Pz"]
# approximate 10-20 positions: (arc from Cz as fraction of 90 deg, azimuth in deg clockwise from nose)
POS = {"Fp1": (.8, 342), "Fp2": (.8, 18), "F7": (.8, 306), "F8": (.8, 54), "T3": (.8, 270), "T4": (.8, 90),
       "T5": (.8, 234), "T6": (.8, 126), "O1": (.8, 198), "O2": (.8, 162), "F3": (.5, 321), "F4": (.5, 39),
       "C3": (.4, 270), "C4": (.4, 90), "P3": (.5, 219), "P4": (.5, 141), "Fz": (.4, 0), "Cz": (0, 0), "Pz": (.4, 180)}
def coords():
    th = np.array([POS[c][0] for c in CH]) * np.pi / 2; az = np.deg2rad([POS[c][1] for c in CH])
    return torch.tensor(np.stack([np.sin(th) * np.sin(az), np.sin(th) * np.cos(az), np.cos(th)], 1), dtype=torch.float32)

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None

class Block(nn.Module):
    """Pre-norm transformer block with optional additive attention bias."""
    def __init__(s, d, h, drop):
        super().__init__()
        s.h = h; s.n1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
        s.n2 = nn.LayerNorm(d); s.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        s.drop = nn.Dropout(drop)
    def forward(s, x, bias=None):                           # x: (N, L, d); bias: (h, L, L)
        N, L, d = x.shape
        q, k, v = s.qkv(s.n1(x)).reshape(N, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype))
        x = x + s.drop(s.o(a.transpose(1, 2).reshape(N, L, d)))
        return x + s.drop(s.mlp(s.n2(x)))

class PhyCSFormer(nn.Module):
    def __init__(s, n_ch=19, n_t=1000, patch=200, d=64, heads=4, depth=3, drop=0.1, n_dom=1):
        super().__init__()
        s.patch, s.P, s.C = patch, n_t // patch, n_ch
        s.wave = nn.Sequential(
            nn.Conv1d(1, 16, 25, stride=2, padding=12), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv1d(16, 32, 9, stride=2, padding=4), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 32, 9, stride=2, padding=4), nn.GroupNorm(4, 32), nn.GELU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(128, d))
        s.spec = nn.Sequential(nn.LayerNorm(NF), nn.Linear(NF, d))
        xyz = coords()
        s.register_buffer("xyz", xyz); s.register_buffer("dist", torch.cdist(xyz, xyz))
        s.ch_emb = nn.Linear(3, d); s.ch_free = nn.Parameter(torch.zeros(n_ch, d))
        s.t_emb = nn.Parameter(torch.zeros(s.P, d)); s.mask_tok = nn.Parameter(torch.zeros(d))
        nn.init.trunc_normal_(s.t_emb, std=.02); nn.init.trunc_normal_(s.mask_tok, std=.02)
        s.dist_scale = nn.Parameter(torch.linspace(0, 2, heads))   # per-head locality strength (head 0 = global)
        s.sp = nn.ModuleList([Block(d, heads, drop) for _ in range(depth)])
        s.tp = nn.ModuleList([Block(d, heads, drop) for _ in range(depth)])
        s.norm = nn.LayerNorm(d)
        s.recon = nn.Linear(d, NF + 2)                             # periodic spectrum + [offset, slope]
        s.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.dom = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_dom)) if n_dom > 1 else None
        s.d = d

    def tokens(s, x, logP, mask=None):
        B = x.shape[0]
        w = s.wave(x.reshape(B * s.C * s.P, 1, s.patch)).reshape(B, s.C, s.P, -1)
        tok = w + s.spec(logP)
        if mask is not None:                                       # mask: (B, C, P) bool, True = hidden
            tok = torch.where(mask[..., None], s.mask_tok.to(tok.dtype).expand_as(tok), tok)
        return tok + (s.ch_emb(s.xyz) + s.ch_free)[None, :, None] + s.t_emb[None, None]

    def forward(s, x, logP=None, mask=None):
        """Returns token features (B,C,P,d) and window embedding (B,d)."""
        if logP is None: logP = token_spectra(x, s.patch)[0]
        h = s.tokens(x, logP, mask); B, C, P, d = h.shape
        bias = -F.softplus(s.dist_scale)[:, None, None] * s.dist[None]          # (heads, C, C)
        for sp, tp in zip(s.sp, s.tp):
            h = sp(h.permute(0, 2, 1, 3).reshape(B * P, C, d), bias).reshape(B, P, C, d).permute(0, 2, 1, 3)
            h = tp(h.reshape(B * C, P, d)).reshape(B, C, P, d)
        h = s.norm(h)
        return h, h.mean((1, 2))

class Classifier(nn.Module):
    def __init__(s, enc, n_cls=2, drop=0.3):
        super().__init__(); s.enc = enc; s.head = nn.Sequential(nn.Dropout(drop), nn.Linear(enc.d, n_cls))
    def forward(s, x): return s.head(s.enc(x)[1])

AUG = {"none": None, "std": (0.8, 1.2, 0.05, 0.1), "strong": (0.7, 1.3, 0.1, 0.2)}   # (scale lo, scale hi, noise sd, channel drop p)
def augment(x, kind="std"):
    """Label-free augmentations: per-channel amplitude scaling, small noise, random channel dropout.
    Pretraining always uses "std"; fine-tuning uses CFG["aug"] (03c winner: "strong")."""
    if AUG[kind] is None: return x
    lo, hi, noise, drop = AUG[kind]
    B, C, _ = x.shape
    x = x * torch.empty(B, C, 1, device=x.device).uniform_(lo, hi)
    x = x + noise * torch.randn_like(x)
    return x * (torch.rand(B, C, 1, device=x.device) > drop)



def new_phycs(n_dom=1):
    return PhyCSFormer(d=CFG["d"], heads=CFG["heads"], depth=CFG["depth"], drop=CFG["drop"], n_dom=n_dom)

class EEGNetEnc(nn.Module):
    # EEGNet-8,2 (Lawhern et al. 2018) feature extractor; classifier is the linear head in Net
    def __init__(self, n_ch=19, n_t=1000, F1=8, D=2, F2=16, k=100, drop=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop), nn.Flatten())
        with torch.no_grad(): self.d = self.net(torch.zeros(1, 1, n_ch, n_t)).shape[1]
    def forward(self, x): return self.net(x.unsqueeze(1))

class Net(nn.Module):
    # encoder + AD/HC head + dataset (domain) head used behind gradient reversal for DANN
    def __init__(s, enc, kind):
        super().__init__(); s.enc, s.kind = enc, kind
        d = enc.d
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 2)) if kind == "phycs" else nn.Linear(d, 2)
        s.domh = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 2))
    def feat(s, x): return s.enc(x)[1] if s.kind == "phycs" else s.enc(x)
    def forward(s, x): return s.head(s.feat(x))


# ---- efficiency: identical protocol to notebook 06 `efficiency()` (batch 256 x 19 ch x 1000 samples, fp16 autocast on GPU,
# 1 warm-up + 3 timed forward passes, FLOPs from torch FlopCounterMode on a single window; FLOPs counted as in torch = 2 x MACs) ----
def efficiency(model, X):
    model = model.to(DEVICE).eval(); x = torch.from_numpy(X).to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc: model(x[:1])
    gflops = fc.get_total_flops() / 1e9
    reps = 3
    with torch.no_grad(), torch.autocast(DEVICE, enabled=AMP):
        model(x)
        if AMP: torch.cuda.synchronize()
        t = time.time()
        for _ in range(reps): model(x)
        if AMP: torch.cuda.synchronize()
    return dict(params=n_par, gflops_per_window=gflops, infer_ms_per_window=(time.time() - t) / reps / len(x) * 1e3)

torch.manual_seed(0)
X = np.random.randn(256, 19, 1000).astype("float32")
torch.set_num_threads(max(1, torch.get_num_threads()))
enc = new_phycs()
clf = Classifier(enc)                       # inference model: encoder + 2-class head
res = {"device": DEVICE + (" " + torch.cuda.get_device_name(0) if AMP else ""), "torch": torch.__version__}
res["inference_model"] = efficiency(clf, X)
# extra: repeat timing 10x for a stable median, and the full training-time module (incl. SSL heads)
ts = []
for _ in range(10): ts.append(efficiency(clf, X)["infer_ms_per_window"])
res["infer_ms_median_of_10"] = float(np.median(ts))
res["params_with_pretrain_heads"] = sum(p.numel() for p in new_phycs().parameters())
print(json.dumps(res, indent=2))
import pandas as pd
pd.DataFrame([dict(model="PhyCS-Former", **res["inference_model"], infer_ms_median10=res["infer_ms_median_of_10"], device=res["device"])]).to_csv("phycs_efficiency.csv", index=False)
print("inference-only params:", sum(p.numel() for n,p in clf.named_parameters() if not (".recon." in "."+n or ".proj." in "."+n or ".dom." in "."+n)))
