"""relations.py with networks for CIFAR-10 while they learn (Section 4.5): how many parts a relation joins, how unfamiliar two in-distribution images look when they
are mixed, and where the unfamiliar sets lie.

    python experiments/relations_learning.py --model c000 --files init,snapshot_1M,snapshot_2M          -> relations_learning/<network>.json

<network>: a folder of $ARPEGGIO_ROOT/ckpt with the snapshots of train/diffusion.py; init: before training.
"""

import argparse
from common import *
from compose import SHARES, moved
from on_the_path import Path
from arpeggio.models import Denoiser, load
from relations import chosen, cut, intact, join


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="folder under $ARPEGGIO_ROOT/ckpt")
    p.add_argument("--files", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--most", type=int, default=1000)
    a = p.parse_args()
    device, folder, q_, out = device_of(a.gpu), f"{ROOT}/ckpt/{a.model}", np.array(SHARES), {}
    some = next(f for f in sorted(os.listdir(folder)) if f.endswith(".pt"))
    checkpoint = torch.load(f"{folder}/{some}", map_location="cpu", weights_only=False)
    images = np.sort(np.random.RandomState(0).permutation(checkpoint["train_idx"])[:10000])
    sample = to_tensor(array("cifar10_train")[:2], device)
    sets = rows("development", "edmc10", a.most)
    x = to_tensor(take(sets[0][1], sets[0][2]), device)
    z, n = cut(x), len(x)
    for file in a.files.split(","):
        if file == "init":
            load("own", f"{folder}/{some}", device)  # makes train/ importable
            from unet import EDMNet

            torch.manual_seed(0)
            net = EDMNet(checkpoint["cfg"]).to(device).eval().requires_grad_(False)
            den = Denoiser(lambda y, sigma, net=net: net(y, sigma))
        else:
            den, net = load("own", f"{folder}/{file}.pt", device)
        read_ = Reader(den, net, sample, sigma_of("edmc10"))
        path = Path(f"{a.model}_{file}", device, lambda: read_images(read_, take("cifar10_train", images), training=True))
        for q in SHARES:
            at = torch.from_numpy(chosen(n, q, np.random.RandomState(2))).to(device)[:, :, None]
            from_ = (torch.arange(n, device=device)[:, None] + torch.from_numpy(np.random.RandomState(3).randint(1, n, (n, 64))).to(device)) % n
            path.add(f"moved|{q}", read_, moved(x, q, np.random.RandomState(1)))
            path.add(f"other|{q}", read_, join(torch.where(at, z.roll(n // 2, 0), z), x.shape))
            path.add(f"others|{q}", read_, join(torch.where(at, z[from_, torch.arange(64, device=device)[None]], z), x.shape))
        for name, arr, i, t in sets[1:]:
            path.add(name, read_, TRANSFORMS[t](to_tensor(take(arr, i), device)))
        r = path.places("moved|0.0")
        P = {m: np.array([r[f"{m}|{q}"]["p"] for q in SHARES]) for m in ("moved", "other", "others")}
        p1 = P["moved"][-1]
        ks = np.linspace(0.5, 10, 951)
        k = float(ks[int(np.argmin([np.sum((P["moved"] - p1 * (1 - intact(q_, k))) ** 2) for k in ks]))])
        out[file] = dict(p1=float(p1), r=k, half=float(P["other"][4] / p1), all=float(P["others"][-1] / p1), sets=r)
        save(out, f"relations_learning/{a.model}.json")
        log(
            a.model,
            file,
            "axes",
            path.law.to_y.shape[1],
            "p1",
            round(p1, 2),
            "r",
            round(k, 2),
            "half of another",
            round(P["other"][4] / p1, 2),
            "told",
            round(1 - 2 ** (1 - k), 2),
            "all others",
            round(P["others"][-1] / p1, 2),
            "moved",
            np.round(P["moved"], 2),
            "other",
            np.round(P["other"], 2),
            "R2",
            round(r["moved|0.5"]["r2"], 2),
            "p",
            {n: round(r[n]["p"], 2) for n, *_ in sets[1:]},
        )


if __name__ == "__main__":
    main()
