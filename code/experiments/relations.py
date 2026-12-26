"""What unfamiliarity counts: the relations between the parts of an image that are lost (Sections 4.1 to 4.3).

    python experiments/relations.py --model edmc10 [--split evaluation --most 2000]          -> relations/<model>[_evaluation].json

The in-distribution images are cut into 8 x 8 patches, and a share q of them, chosen anew for every image,

    moved     change places among themselves,
    other     are replaced by the patches at the same places of one other in-distribution image,
    others    are replaced by the patches at the same places of other in-distribution images, every patch from another one,
    <set>     are replaced by the patches at the same places of one image of an out-of-distribution set.

A relation joins r parts.  It survives if all of them stay together:  (1 - q)^r of the relations when patches move or come from many images, (1 - q)^r + q^r when they
come from one other image, (1 - q)^r + s q^r when that image is unfamiliar and has kept a share s.  r is read off the first curve; the others follow without a
number to choose.  p is the slope of the law against the images as they are; p1 its value when all patches have moved.
"""

import argparse
from common import *
from compose import SHARES, moved
from on_the_path import Path


def cut(x, k=8):
    n, C, H, W = x.shape
    s = H // k
    return x.view(n, C, k, s, k, s).permute(0, 2, 4, 1, 3, 5).reshape(n, k * k, C * s * s)


def join(z, shape, k=8):
    n, C, H, W = shape
    s = H // k
    return z.view(n, k, k, C, s, s).permute(0, 3, 1, 4, 2, 5).reshape(shape)


def chosen(n, share, draw, P=64):
    """[n, P], for every image this share of the patches"""
    at = np.zeros((n, P), bool)
    np.put_along_axis(at, draw.rand(n, P).argsort(1)[:, : int(round(share * P))], True, 1)
    return at


def intact(q, k):
    return (1 - q) ** k


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=KEYS)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--most", type=int, default=1000)
    p.add_argument("--split", default="development")
    a = p.parse_args()
    key, device, n = a.model, device_of(a.gpu), a.most
    path = Path(key, device)
    log(key, "path")
    sets, net = rows(a.split, key, n), reader(key, device, compiled=True)
    q_ = np.array(SHARES)
    pictures = {name: to_tensor(take(images, indices), device) for name, images, indices, transform in sets}
    id_set = sets[0][0]
    x = pictures[id_set]
    z = cut(x)
    n = len(x)
    read_ = lambda name, y: path.add(name, net, y)
    for q in SHARES:
        read_(f"moved|{q}", moved(x, q, np.random.RandomState(1)))
        at = torch.from_numpy(chosen(n, q, np.random.RandomState(2))).to(device)[:, :, None]
        read_(f"other|{q}", join(torch.where(at, z.roll(n // 2, 0), z), x.shape))
        from_ = torch.from_numpy(np.random.RandomState(3).randint(1, n, (n, 64))).to(device)
        from_ = (torch.arange(n, device=device)[:, None] + from_) % n  # never the image itself
        read_(f"others|{q}", join(torch.where(at, z[from_, torch.arange(64, device=device)[None]], z), x.shape))
        for name in list(pictures)[1:]:
            w = cut(pictures[name])
            w = w[torch.arange(n, device=device) % len(w)]
            read_(f"{name}|{q}", join(torch.where(at, w, z), x.shape))
    out = path.places("moved|0.0")
    save(dict(id=id_set, shares=SHARES, sets=out), f"relations/{key}{'' if a.split == 'development' else '_' + a.split}.json")
    P = {m: np.array([out[f"{m}|{q}"]["p"] for q in SHARES]) for m in ("moved", "other", "others", *list(pictures)[1:])}
    p1 = P["moved"][-1]
    ks = np.linspace(1, 10, 901)
    k = float(ks[int(np.argmin([np.sum((P["moved"] - p1 * (1 - intact(q_, k))) ** 2) for k in ks]))])
    rms = lambda e: round(float(np.sqrt(np.mean(np.square(e)))), 3)
    log(key, "p1", round(p1, 2), "k", round(k, 2), "moved", np.round(P["moved"], 2), "rms", rms(P["moved"] - p1 * (1 - intact(q_, k))))
    told = p1 * (1 - intact(q_, k) - q_**k * (q_ > 0))
    log("   other ", np.round(P["other"], 2), "told", np.round(told, 2), "rms", rms(P["other"] - told))
    log("   others", np.round(P["others"], 2), "told", np.round(p1 * (1 - intact(q_, k)), 2), "rms", rms(P["others"] - p1 * (1 - intact(q_, k))))
    errors = []
    for m in list(pictures)[1:]:
        told = p1 * (1 - intact(q_, k) - (1 - P[m][-1] / p1) * q_**k * (q_ > 0))
        errors.append((P[m] - told)[1:-1])
        log(f"   {m:20s}", np.round(P[m], 2), "told", np.round(told, 2), "rms", rms(errors[-1]))
    log(
        key,
        "all unfamiliar sets, 0 < q < 1: rms",
        rms(np.concatenate(errors)),
        "with a straight line between the ends",
        rms(np.concatenate([(P[m] - q_ * P[m][-1])[1:-1] for m in list(pictures)[1:]])),
    )


if __name__ == "__main__":
    main()
