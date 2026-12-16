"""v3: 64x64 cats from Oxford-IIIT Pet (12 cat breeds), same residual + attention U-Net as v2.

python prep_pets.py --data-dir data/pets                      # once: builds data/pets/pets_cat64.npz
python cat_diffusion3.py --epochs 600 --amp                   # train; rerun the same command to resume
python cat_diffusion3.py --gen 64                             # 64 samples from EMA weights
python cat_diffusion3.py --check 64                           # nearest training cat for each of 64 samples

Outputs go to --out (default runs/v3c): ckpt.pt, samples_epN.png, samples_latest.png, gen_N.png, check.png
"""
import argparse, copy, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import save_image

from cat_diffusion import Diffusion, DEVICE
from cat_diffusion2 import UNet

IMG = 64


def load_data(path):
    z = np.load(path)
    f = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float().div(255)  # N,3,H,W in [0,1]
    return f(z["train"]), f(z["test"])


def sample_many(diff, ema, n, chunk=32):
    return torch.cat([diff.sample(ema, min(chunk, n - i), size=IMG).cpu() for i in range(0, n, chunk)])


def check(diff, ema, train, test, n, out):
    """Generate n cats; for each find the nearest training cat (pixel L2). Two rows per 8 samples: generated, nearest."""
    flat = lambda a: a.flatten(1)
    base = torch.cdist(flat(test), flat(train)).min(1).values
    gen = sample_many(diff, ema, n)
    dist, idx = torch.cdist(flat(gen), flat(train)).min(1)
    print(f"generated -> nearest train: mean {dist.mean():.2f} median {dist.median():.2f} min {dist.min():.2f} max {dist.max():.2f}")
    print(f"baseline (held-out real cat -> nearest train): mean {base.mean():.2f} median {base.median():.2f} min {base.min():.2f}")
    print(f"generated closer than the closest real held-out cat: {int((dist < base.min()).sum())} / {n}")
    rows = []
    for b in range(0, n, 8):
        rows += [gen[b:b + 8], train[idx[b:b + 8]]]
    save_image(torch.cat(rows), out, nrow=8, padding=1)
    print(f"saved {out} (rows alternate: generated / nearest training cat)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pets/pets_cat64.npz")
    ap.add_argument("--out", default="runs/v3c")
    ap.add_argument("--schedule", choices=["linear", "cosine"], default="cosine")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--base", type=int, default=96, help="base channels (multiple of 32)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--amp", action="store_true", help="fp16 mixed precision (CUDA only)")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps this launch (smoke test)")
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--check", type=int, default=0, metavar="N", help="memorization check with N samples")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt.pt"
    inference = bool(a.gen or a.check)

    ck = torch.load(ckpt, map_location=DEVICE) if ckpt.exists() else None
    if inference and not ck:
        raise SystemExit(f"no checkpoint at {ckpt}")
    cfg = ck["cfg"] if ck else dict(base=a.base, dropout=a.dropout, img=IMG)
    model = UNet(**cfg).to(DEVICE)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    start_ep = step = 0
    if ck:
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        start_ep, step = ck["epoch"], ck["step"]
        print(f"resumed from epoch {start_ep}")
    diff = Diffusion(schedule=a.schedule, clip=a.schedule == "cosine")
    print(f"device: {DEVICE} | params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M | cfg: {cfg}")

    train, test = load_data(a.data)
    if a.gen:
        save_image(sample_many(diff, ema, a.gen), out / f"gen_{a.gen}.png", nrow=8, padding=1)
        print(f"saved {out / f'gen_{a.gen}.png'}"); return
    if a.check:
        check(diff, ema, train, test, a.check, out / "check.png"); return

    data = (train * 2 - 1).to(DEVICE)
    steps_per_epoch = len(data) // a.batch
    print(f"{len(data)} train cats ({len(test)} held out), {steps_per_epoch} steps/epoch, lr {a.lr}, ema {a.ema}")
    amp = a.amp and DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def save(ep):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep, "step": step, "cfg": cfg}, ckpt)

    launch, done_ep, stopped = 0, start_ep, False
    for ep in range(start_ep, a.epochs):
        perm = torch.randperm(len(data), device=DEVICE)
        total = 0.0
        for i in range(steps_per_epoch):
            x = data[perm[i * a.batch:(i + 1) * a.batch]]
            flip = torch.rand(len(x), device=DEVICE) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = diff.loss(model, x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                decay = min(a.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            step += 1; launch += 1; total += loss.item()
            if a.max_steps and launch >= a.max_steps:
                stopped = True
                break
        print(f"epoch {ep+1} step {step} avg loss {total/steps_per_epoch:.4f}", flush=True)
        if stopped:
            break
        done_ep = ep + 1
        if done_ep % a.save_every == 0:
            save(done_ep)
        if done_ep % a.sample_every == 0:
            save_image(sample_many(diff, ema, 16), out / f"samples_ep{done_ep}.png", nrow=4, padding=1)

    save(done_ep)
    t0 = time.time()
    save_image(sample_many(diff, ema, 16), out / "samples_latest.png", nrow=4, padding=1)
    print(f"sampled in {time.time()-t0:.0f}s -> {out/'samples_latest.png'}")


if __name__ == "__main__":
    main()
