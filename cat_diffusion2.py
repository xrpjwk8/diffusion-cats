"""v2: residual + self-attention U-Net, two-stage training (animals pretrain -> cat fine-tune).

python cat_diffusion2.py --stage pretrain          # CIFAR-10 animals (bird cat deer dog frog horse), 30k images
python cat_diffusion2.py --stage finetune          # init from pretrain, train on cats only
python cat_diffusion2.py --stage finetune --gen 64 # sample from fine-tuned EMA weights
python cat_diffusion2.py --stage finetune --check  # memorization check (nearest training cat)

Rerunning a command resumes from runs/v2/<stage>/ckpt.pt. Use --out-root to put runs on Google Drive.
Reuses Diffusion / sampling / memorization check from cat_diffusion.py.
"""
import argparse, copy, math, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

import cat_diffusion as v1
from cat_diffusion import Diffusion, SinusoidalTimeEmbedding, DEVICE, check_memorization

ANIMALS = (2, 3, 4, 5, 6, 7)  # bird cat deer dog frog horse
STAGES = {  # per-stage defaults
    "pretrain": dict(classes=ANIMALS, lr=2e-4, ema=0.9999, sample_every=10, epochs=100),
    "finetune": dict(classes=(v1.CAT,), lr=1e-4, ema=0.999, sample_every=25, epochs=150),
}


# ---------------------------------------------------------------- model
class ResBlock(nn.Module):
    """GN -> SiLU -> conv (+time) -> GN -> SiLU -> dropout -> conv, plus skip."""

    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = nn.GroupNorm(32, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(t))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    """Multi-head self-attention over all pixels of the feature map (global structure)."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = (a.transpose(-1, -2) for a in qkv.unbind(1))  # (B, heads, N, d)
        o = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(o.transpose(-1, -2).reshape(B, C, H, W))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Seq(nn.Module):
    """Runs layers in order; only ResBlock receives the time embedding."""

    def __init__(self, *layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, t):
        for layer in self.layers:
            x = layer(x, t) if isinstance(layer, ResBlock) else layer(x)
        return x


class UNet(nn.Module):
    def __init__(self, base=96, mults=(1, 2, 2, 2), n_res=2, attn_res=(16, 8), dropout=0.1, img=32):
        super().__init__()
        assert base % 32 == 0, "base must be divisible by 32 (GroupNorm)"
        tdim = base * 4
        self.time = nn.Sequential(SinusoidalTimeEmbedding(base), nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(3, base, 3, padding=1)

        self.down = nn.ModuleList()
        skips, ch, res = [base], base, img
        for i, m in enumerate(mults):
            for _ in range(n_res):
                layers = [ResBlock(ch, base * m, tdim, dropout)]
                ch = base * m
                if res in attn_res:
                    layers.append(Attention(ch))
                self.down.append(Seq(*layers)); skips.append(ch)
            if i < len(mults) - 1:
                self.down.append(Seq(Downsample(ch))); skips.append(ch); res //= 2

        self.mid = Seq(ResBlock(ch, ch, tdim, dropout), Attention(ch), ResBlock(ch, ch, tdim, dropout))

        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for j in range(n_res + 1):
                layers = [ResBlock(ch + skips.pop(), base * m, tdim, dropout)]
                ch = base * m
                if res in attn_res:
                    layers.append(Attention(ch))
                if i > 0 and j == n_res:
                    layers.append(Upsample(ch)); res *= 2
                self.up.append(Seq(*layers))

        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, 3, 3, padding=1))

    def forward(self, x, t):
        t = self.time(t)
        h = self.conv_in(x)
        hs = [h]
        for m in self.down:
            h = m(h, t); hs.append(h)
        h = self.mid(h, t)
        for m in self.up:
            h = m(torch.cat([h, hs.pop()], dim=1), t)
        return self.out(h)


# ---------------------------------------------------------------- data
def make_dataset(classes, train, tf, data_dir):
    ds = datasets.CIFAR10(data_dir, train=train, download=True, transform=tf)
    keep = set(classes)
    return Subset(ds, [i for i, y in enumerate(ds.targets) if y in keep])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="target total epochs for this stage")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ema", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=500, help="lr warmup steps")
    ap.add_argument("--base", type=int, default=96, help="base channels (multiple of 32)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true", help="fp16 mixed precision (CUDA only)")
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--sample-every", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps this launch (smoke test)")
    ap.add_argument("--out-root", default="runs/v2")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--gen", type=int, default=0, help="generate N images from checkpoint EMA")
    ap.add_argument("--check", action="store_true", help="memorization check (cats)")
    a = ap.parse_args()

    P = STAGES[a.stage]
    epochs = a.epochs or P["epochs"]
    lr = a.lr or P["lr"]
    ema_decay = a.ema or P["ema"]
    sample_every = a.sample_every or P["sample_every"]
    v1.DATA_DIR = a.data_dir

    out = Path(a.out_root) / a.stage
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt.pt"
    pre_ckpt = Path(a.out_root) / "pretrain" / "ckpt.pt"
    inference = a.gen or a.check

    # decide where weights come from
    resume = ckpt.exists()
    src = ckpt if resume else (pre_ckpt if a.stage == "finetune" and not inference else None)
    if inference and not resume:
        raise SystemExit(f"no checkpoint at {ckpt}")
    if a.stage == "finetune" and not resume and not pre_ckpt.exists():
        raise SystemExit(f"fine-tune needs a pretrained checkpoint at {pre_ckpt} (run --stage pretrain first)")
    ck = torch.load(src, map_location=DEVICE) if src else None

    cfg = ck["cfg"] if ck else dict(base=a.base, dropout=a.dropout)
    model = UNet(**cfg).to(DEVICE)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    start_ep = step = 0
    if ck:
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        if resume:
            opt.load_state_dict(ck["opt"]); start_ep, step = ck["epoch"], ck["step"]
            print(f"resumed {a.stage} from epoch {start_ep}")
        else:
            print(f"initialized from pretrain ({pre_ckpt}, epoch {ck['epoch']})")
    diff = Diffusion()
    print(f"device: {DEVICE} | params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M | cfg: {cfg}")

    if a.gen:
        n = a.gen
        imgs = torch.cat([diff.sample(ema, min(32, n - i)) for i in range(0, n, 32)])
        nrow = int(math.sqrt(n)) if int(math.sqrt(n)) ** 2 == n else 8
        save_image(imgs, out / f"gen_{n}.png", nrow=nrow, padding=1)
        print(f"saved {out / f'gen_{n}.png'}")
        return
    if a.check:
        check_memorization(diff, ema, out / "check.png")
        return

    tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                             transforms.Lambda(lambda x: x * 2 - 1)])
    ds = make_dataset(P["classes"], True, tf, a.data_dir)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=2 if DEVICE == "cuda" else 0)
    print(f"stage {a.stage}: {len(ds)} images, {len(dl)} steps/epoch, lr {lr}, ema {ema_decay}")

    amp = a.amp and DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def save(ep):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep, "step": step, "cfg": cfg}, ckpt)

    launch, done_ep, stopped = 0, start_ep, False
    for ep in range(start_ep, epochs):
        total, n = 0.0, 0
        for x, _ in dl:
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / a.warmup)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = diff.loss(model, x.to(DEVICE))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                decay = min(ema_decay, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            step += 1; launch += 1
            total += loss.item(); n += 1
            if a.max_steps and launch >= a.max_steps:
                stopped = True
                break
        print(f"epoch {ep+1} step {step} avg loss {total/max(n,1):.4f}", flush=True)
        if stopped:
            break
        done_ep = ep + 1
        if done_ep % a.save_every == 0:
            save(done_ep)
        if done_ep % sample_every == 0:
            save_image(diff.sample(ema, 16), out / f"samples_ep{done_ep}.png", nrow=4)

    save(done_ep)
    t0 = time.time()
    save_image(diff.sample(ema, 16), out / "samples_latest.png", nrow=4)
    print(f"sampled in {time.time()-t0:.0f}s -> {out/'samples_latest.png'}")


if __name__ == "__main__":
    main()
