"""Cat diffusion: small self-contained DDPM trained on CIFAR-10 cats only (32x32).

python cat_diffusion.py --epochs 300     # train; rerun same command to resume
python cat_diffusion.py --check          # generate cats + show nearest training cat (memorization check)

Outputs go to runs/cat/ (ckpt.pt, samples_epN.png, samples_latest.png, check.png)
"""
import argparse, copy, math, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

CAT = 3  # CIFAR-10 label index of "cat"
DATA_DIR = "./data"  # CIFAR-10 download location (overridable by importers)
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------- model
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        args = t[:, None].float() * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class Block(nn.Module):
    """conv -> +time -> conv -> resample (down: stride-2 conv, up: transposed conv)"""

    def __init__(self, in_ch, out_ch, tdim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(tdim, out_ch)
        if up:  # input is [x, skip] concatenated -> 2*in_ch
            self.conv1 = nn.Conv2d(2 * in_ch, out_ch, 3, padding=1)
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.resample = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        # GroupNorm instead of BatchNorm: no running stats, so train/eval behave the same
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act = nn.ReLU()

    def forward(self, x, t):
        h = self.norm1(self.act(self.conv1(x)))
        h = h + self.act(self.time_mlp(t))[:, :, None, None]
        h = self.norm2(self.act(self.conv2(h)))
        return self.resample(h)


class UNet(nn.Module):
    def __init__(self, channels=(64, 128, 256, 512), tdim=256, img_ch=3):
        super().__init__()
        up_channels = channels[::-1]
        self.time_mlp = nn.Sequential(SinusoidalTimeEmbedding(tdim), nn.Linear(tdim, tdim), nn.GELU())
        self.conv0 = nn.Conv2d(img_ch, channels[0], 3, padding=1)
        self.downs = nn.ModuleList([Block(channels[i], channels[i + 1], tdim) for i in range(len(channels) - 1)])
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i + 1], tdim, up=True) for i in range(len(channels) - 1)])
        self.out = nn.Conv2d(channels[0], img_ch, 1)

    def forward(self, x, t):
        t = self.time_mlp(t)
        x = self.conv0(x)
        skips = []
        for down in self.downs:
            x = down(x, t)
            skips.append(x)
        for up in self.ups:
            x = up(torch.cat((x, skips.pop()), dim=1), t)
        return self.out(x)


# ---------------------------------------------------------------- diffusion
class Diffusion:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device=DEVICE,
                 schedule="linear", clip=False):
        self.T, self.device, self.clip = timesteps, device, clip
        if schedule == "cosine":  # Nichol & Dhariwal 2021: alpha_hat(t) = cos^2((t/T+s)/(1+s) * pi/2)
            s = 0.008
            f = torch.cos((torch.arange(timesteps + 1, dtype=torch.float64) / timesteps + s) / (1 + s) * math.pi / 2) ** 2
            self.beta = (1 - f[1:] / f[:-1]).clamp(max=0.999).float().to(device)
        else:
            self.beta = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=self.device)
        eps = torch.randn_like(x0)
        ah = self.alpha_hat[t][:, None, None, None]
        x_t = ah.sqrt() * x0 + (1 - ah).sqrt() * eps
        return F.mse_loss(model(x_t, t), eps)

    @torch.no_grad()
    def sample(self, model, n, size=32):
        was_training = model.training
        model.eval()
        x = torch.randn(n, 3, size, size, device=self.device)
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            eps = model(x, t)
            a, ah, b = self.alpha[i], self.alpha_hat[i], self.beta[i]
            noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            if self.clip:  # clip predicted x0 to [-1,1], then use the DDPM posterior mean
                ah_prev = self.alpha_hat[i - 1] if i > 0 else torch.ones_like(ah)
                x0 = ((x - (1 - ah).sqrt() * eps) / ah.sqrt()).clamp(-1, 1)
                mean = (ah_prev.sqrt() * b / (1 - ah)) * x0 + (a.sqrt() * (1 - ah_prev) / (1 - ah)) * x
                var = b * (1 - ah_prev) / (1 - ah)
                x = mean + var.sqrt() * noise
            else:
                x = (x - (1 - a) / (1 - ah).sqrt() * eps) / a.sqrt() + b.sqrt() * noise
        model.train(was_training)
        return (x.clamp(-1, 1) + 1) / 2


# ---------------------------------------------------------------- main
def cat_dataset(train, tf):
    ds = datasets.CIFAR10(DATA_DIR, train=train, download=True, transform=tf)
    return Subset(ds, [i for i, y in enumerate(ds.targets) if y == CAT])


def load_ckpt(path, model, ema, opt=None):
    ck = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    if opt:
        opt.load_state_dict(ck["opt"])
    return ck["epoch"], ck["step"]


def check_memorization(diff, ema, out):
    """Generate cats, find nearest training cat (pixel L2). Row 1 = generated, row 2 = nearest train cat."""
    to01 = transforms.ToTensor()
    train = torch.stack([x for x, _ in cat_dataset(True, to01)]).to(DEVICE)
    test = torch.stack([x for x, _ in cat_dataset(False, to01)]).to(DEVICE)
    flat = lambda a: a.flatten(1)
    base = torch.cdist(flat(test), flat(train)).min(1).values.mean().item()

    gen = diff.sample(ema, 16)
    d = torch.cdist(flat(gen), flat(train))
    dist, idx = d.min(1)
    save_image(torch.cat([gen, train[idx]]), out, nrow=16, padding=1)
    print("nearest-train distance per generated cat:", [round(v, 1) for v in dist.tolist()])
    print(f"baseline (real held-out test cat -> nearest train cat), mean: {base:.1f}")
    print("generated << baseline  => likely memorized.  similar or larger => new cats.")
    print(f"saved {out}  (top row generated, bottom row nearest training cat)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300, help="target total epochs (resume continues up to it)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--save-every", type=int, default=5, help="checkpoint every N epochs")
    ap.add_argument("--sample-every", type=int, default=25, help="sample grid every N epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps this launch (smoke test)")
    ap.add_argument("--out", default="runs/cat")
    ap.add_argument("--gen", type=int, default=0, help="generate N cats from checkpoint (EMA) into gen_N.png")
    ap.add_argument("--check", action="store_true", help="memorization check instead of training")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "ckpt.pt"

    model = UNet().to(DEVICE)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    diff = Diffusion()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device: {DEVICE} | params: {n_params/1e6:.1f}M")

    if args.check:
        load_ckpt(ckpt, model, ema)
        check_memorization(diff, ema, out / "check.png")
        return

    if args.gen:
        load_ckpt(ckpt, model, ema)
        imgs = torch.cat([diff.sample(ema, min(32, args.gen - i)) for i in range(0, args.gen, 32)])
        save_image(imgs, out / f"gen_{args.gen}.png", nrow=int(math.sqrt(args.gen)) if args.gen == int(math.sqrt(args.gen)) ** 2 else 8, padding=1)
        print(f"saved {out / f'gen_{args.gen}.png'}")
        return

    tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                             transforms.Lambda(lambda x: x * 2 - 1)])
    ds = cat_dataset(True, tf)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)
    print(f"cats: {len(ds)} | steps/epoch: {len(dl)}")

    start_ep = step = 0
    if ckpt.exists():
        start_ep, step = load_ckpt(ckpt, model, ema, opt)
        print(f"resumed from epoch {start_ep}")

    def save(ep):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "epoch": ep, "step": step}, ckpt)

    launch_steps, done_ep, stopped = 0, start_ep, False
    for ep in range(start_ep, args.epochs):
        total, n = 0.0, 0
        for x, _ in dl:
            loss = diff.loss(model, x.to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - args.ema)
            step += 1; launch_steps += 1
            total += loss.item(); n += 1
            if args.max_steps and launch_steps >= args.max_steps:
                stopped = True
                break
        print(f"epoch {ep+1} step {step} avg loss {total/max(n,1):.4f}", flush=True)
        if stopped:
            break
        done_ep = ep + 1
        if done_ep % args.save_every == 0:
            save(done_ep)
        if done_ep % args.sample_every == 0:
            save_image(diff.sample(ema, 16), out / f"samples_ep{done_ep}.png", nrow=4)

    save(done_ep)
    t0 = time.time()
    save_image(diff.sample(ema, 16), out / "samples_latest.png", nrow=4)
    print(f"sampled in {time.time()-t0:.0f}s -> {out/'samples_latest.png'}")


if __name__ == "__main__":
    main()
