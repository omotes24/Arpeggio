"""Relations that are lost twice: unfamiliar images whose patches change places (Section 4.3).

    python experiments/compose.py --model edmc10 [--split evaluation --most 2000]          -> compose/<model>[_evaluation].json

The images of every natural set are read as they are and with a growing share q of their 8 x 8 patches in other places (chosen anew for every image).  For every set
and every q: p, the slope of the law against the in-distribution images as they are, its R^2, and quartiles of p(x).  If p is the share of the relations between the
parts of an image that the network does not find, the relations that an unfamiliar image keeps and those that survive the moves are independent, and

    1 - p(set, q) / p1  =  (1 - p(set, 0) / p1) (1 - p(in-distribution, q) / p1),        p1 = p(in-distribution, 1),

without any number to choose (Eq. 7).
"""

import argparse
from common import *
from on_the_path import Path

SHARES = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


def moved(x, share, draw, k=8):
    """images [n, C, H, W] in which this share of the k x k patches changes places among themselves (a cycle: each of them moves), other patches in every image"""
    n, C, H, W = x.shape
    s, P, m = H // k, k * k, int(round(share * k * k))
    if m < 2:
        return x
    order = np.tile(np.arange(P), (n, 1))
    chosen = draw.rand(n, P).argsort(1)[:, :m]
    np.put_along_axis(order, chosen, np.roll(chosen, 1, 1), 1)
    z = x.view(n, C, k, s, k, s).permute(0, 2, 4, 1, 3, 5).reshape(n, P, C * s * s)
    z = z.gather(1, torch.from_numpy(order).to(x.device)[:, :, None].expand(-1, -1, C * s * s))
    return z.view(n, k, k, C, s, s).permute(0, 3, 1, 4, 2, 5).reshape(n, C, H, W)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=KEYS)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--most", type=int, default=1000)
    p.add_argument("--split", default="development")
    a = p.parse_args()
    key, device = a.model, device_of(a.gpu)
    path = Path(key, device)
    log(key, "path")
    sets, net = rows(a.split, key, a.most), reader(key, device, compiled=True)
    for name, images, indices, transform in sets:
        x = take(images, indices)
        for q in SHARES:
            draw = np.random.RandomState(1)
            path.add(f"{name}|{q}", net, moved(TRANSFORMS[transform](to_tensor(x, device)), q, draw))
        log(key, name, "read")
    id_set = sets[0][0]
    out = path.places(f"{id_set}|0.0")
    save(dict(id=id_set, shares=SHARES, sets=out), f"compose/{key}{'' if a.split == 'development' else '_' + a.split}.json")
    P = {n: np.array([out[f"{n}|{q}"]["p"] for q in SHARES]) for n, *_ in sets}
    top = P[id_set][-1]
    keeps = 1 - P[id_set] / top
    log(key, "in-distribution", np.round(P[id_set], 2))
    every = []
    for n in P:
        if n != id_set:
            told = top * (1 - (1 - P[n][0] / top) * keeps)
            every.append((P[n], told, P[n][0] + P[id_set], np.maximum(P[n][0], P[id_set])))
            log(f"   {n:20s} p {np.round(P[n], 2)} product {np.round(told, 2)} R2 {np.round([out[f'{n}|{q}']['r2'] for q in SHARES], 2)}")
    e = np.array(every)[:, :, 1:]
    rms = lambda k: round(float(np.sqrt(np.mean((e[:, 0] - e[:, k]) ** 2))), 3)
    log(key, "root mean square error: product", rms(1), "sum", rms(2), "larger one", rms(3))


if __name__ == "__main__":
    main()
