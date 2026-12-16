"""Build a small 64x64 cat dataset from Oxford-IIIT Pet (12 cat breeds, ~2.4k images).

python prep_pets.py --data-dir data/pets            # needs images.tar.gz + annotations/list.txt inside
-> data/pets/pets_cat64.npz   (train: N,64,64,3 uint8 / test: held-out 10%, for the memorization baseline)

Each photo is center-cropped to a square (shorter side) and resized to 64x64.
"""
import argparse, tarfile
from pathlib import Path
import numpy as np
from PIL import Image


def cat_names(list_txt):
    names = []
    for line in open(list_txt):
        if line.startswith("#"):
            continue
        name, _cls, species, _breed = line.split()
        if species == "1":  # 1 = cat, 2 = dog
            names.append(name)
    return set(names)


def square64(img, size):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((size, size), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/pets")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.data_dir)

    ann = d / "annotations" / "list.txt"
    if not ann.exists():
        with tarfile.open(d / "annotations.tar.gz") as t:
            t.extract("annotations/list.txt", d)
    wanted = cat_names(ann)

    imgs, names = [], []
    with tarfile.open(d / "images.tar.gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".jpg"):
                continue
            stem = Path(m.name).stem
            if stem in wanted:
                imgs.append(np.asarray(square64(Image.open(t.extractfile(m)), a.size)))
                names.append(stem)
    order = np.argsort(names)  # deterministic order, then seeded split
    x = np.stack(imgs)[order]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(x))
    n_test = int(len(x) * a.test_frac)
    test, train = x[perm[:n_test]], x[perm[n_test:]]
    out = d / f"pets_cat{a.size}.npz"
    np.savez_compressed(out, train=train, test=test)
    print(f"cats found: {len(x)} (expected 2371) | train {len(train)} test {len(test)} | saved {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
