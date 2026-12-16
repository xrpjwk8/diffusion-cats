"""Train / resume diffusion model.

python train01.py --epochs 20                          # CIFAR-10, run name "cifar10"
python train01.py --epochs 40                          # resume same run, train until epoch 40
python train01.py --data ~/pics/cats --name cats --epochs 50   # any image folder (jpg/png, recursive)
"""
import argparse, time, torch
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from diffusion01 import Diffusion, DiffusionConfig

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="cifar10", help="'cifar10' or path to an image folder")
ap.add_argument("--name", default=None, help="run name (checkpoint dir). default: dataset name")
ap.add_argument("--epochs", type=int, default=1, help="target total epochs (resume continues up to this)")
ap.add_argument("--max-steps", type=int, default=None, help="stop after N steps total this launch (smoke test)")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--sample-every", type=int, default=5, help="save sample grid every N epochs")
args = ap.parse_args()


class FolderImages(Dataset):
    def __init__(self, root, tf):
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self.files = sorted(p for p in Path(root).expanduser().rglob("*") if p.suffix.lower() in exts)
        if not self.files:
            raise SystemExit(f"no images found in {root}")
        self.tf = tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB")), 0


cfg = DiffusionConfig()
S = cfg.image_size
tf = transforms.Compose([
    transforms.Resize(S), transforms.CenterCrop(S),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), transforms.Lambda(lambda x: x * 2 - 1),
])
if args.data == "cifar10":
    ds = datasets.CIFAR10("./data", train=True, download=True, transform=tf)
    name = args.name or "cifar10"
else:
    ds = FolderImages(args.data, tf)
    name = args.name or Path(args.data).expanduser().name
dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)

run = Path("runs") / name
run.mkdir(parents=True, exist_ok=True)
ckpt_path = run / "ckpt.pt"

print("device:", cfg.device, "| images:", len(ds), "| run:", run)
diff = Diffusion(cfg)
opt = torch.optim.AdamW(diff.model.parameters(), lr=args.lr)
start_ep, step = 0, 0
if ckpt_path.exists():
    ck = torch.load(ckpt_path, map_location=cfg.device)
    diff.model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    start_ep, step = ck["epoch"], ck["step"]
    print(f"resumed from epoch {start_ep}")


def save(ep):
    torch.save({"model": diff.model.state_dict(), "opt": opt.state_dict(),
                "epoch": ep, "step": step}, ckpt_path)


stop = False
launch_steps = 0
for ep in range(start_ep, args.epochs):
    total, n = 0.0, 0
    for x, _ in dl:
        x = x.to(cfg.device)
        loss = diff(x)
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1; launch_steps += 1
        total += loss.item(); n += 1
        if step % 50 == 0:
            print(f"ep {ep+1} step {step} loss {loss.item():.4f}", flush=True)
        if args.max_steps and launch_steps >= args.max_steps:
            stop = True
            break
    done_ep = ep + 1 if not stop else ep  # partial epoch does not count
    print(f"== epoch {ep+1} avg loss {total/max(n,1):.4f}", flush=True)
    save(done_ep)
    if not stop and (done_ep % args.sample_every == 0 or done_ep == args.epochs):
        save_image(diff.sample(16), run / f"samples_ep{done_ep}.png", nrow=4)
    if stop:
        break

t0 = time.time()
save_image(diff.sample(16), run / "samples_latest.png", nrow=4)
print(f"sampled in {time.time()-t0:.0f}s -> {run/'samples_latest.png'}")
