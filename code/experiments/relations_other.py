"""relations.py and compose.py with another generative model (Section 6, Appendix G).

    python experiments/relations_other.py --model flow_cifar10 [--kept 10000] [--most 1000] [--mixed]          -> relations/<model>.json, compose/<model>.json

The in-distribution images with patches that move, that come from other in-distribution images or from an unfamiliar one, and all sets with patches that move.  The
paper used 1,000 images of each set, 500 for DiT.  --mixed: only the patches of unfamiliar images, added to a finished relations/<model>.json.
"""

import argparse
from common import *

sys.path.insert(0, f"{CODE}/other_models")
from generators import MODELS, lists, load, tensor
from compose import SHARES, moved
from on_the_path import Path
from relations import chosen, cut, intact, join


class Made:
    """images that are made when they are read: make([numbers of images]) -> [n, C, H, W]"""

    def __init__(self, n, make):
        self.n, self.make = n, make

    def __len__(self):
        return self.n

    def __getitem__(self, part):
        return self.make(np.arange(self.n)[part])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--kept", type=int, default=10000)
    p.add_argument("--most", type=int, default=1000)
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    key, device = a.model, device_of(a.gpu)
    name, _, batch = MODELS[key]
    net, sets, q_ = load(key, device), lists(key), np.array(SHARES)
    id_set = sets[0][0]
    images = lambda arr, i: tensor(np.stack([array(arr)[int(j)] for j in i]), device)

    def training():
        pick = np.sort(np.random.RandomState(0).permutation(len(array(name)))[: a.kept])
        parts = []
        for i in range(0, len(pick), batch):
            parts.append(net(images(name, pick[i : i + batch]), True).stored())
        log(key, len(pick), "training images read")
        return Reading.cat(parts)

    path = Path(key, device, training)
    log(key, "path", path.law.to_y.shape[1], "axes")

    def read_(n, y):
        path.add(n, net, y, batch)

    def into(home, own, transform, q):
        """in-distribution images `home`, this share of their patches from the images `own`"""
        at = chosen(len(home), q, np.random.RandomState(2))[:, :, None]

        def make(k):
            x = tensor(home[k], device)
            other = TRANSFORMS[transform](tensor(own[k % len(own)], device))
            return join(torch.where(torch.from_numpy(at[k]).to(device), cut(other), cut(x)), x.shape)

        return Made(len(home), make)

    for n, arr, i, t in sets:
        own = np.stack([array(arr)[int(j)] for j in list(i)[: a.most]])
        if n == id_set:
            home = own
        else:
            for q in SHARES:
                read_(f"into {n}|{q}", into(home, own, t, q))
        if a.mixed:
            if n == id_set:
                read_(f"{n}|0.0", Made(len(home), lambda k: tensor(home[k], device)))
            continue
        x = TRANSFORMS[t](tensor(own, device))
        for q in SHARES:
            read_(f"{n}|{q}", moved(x, q, np.random.RandomState(1)))
        if n == id_set:
            z, m = cut(x), len(x)
            for q in SHARES:
                at = torch.from_numpy(chosen(m, q, np.random.RandomState(2))).to(device)[:, :, None]
                read_(f"other|{q}", join(torch.where(at, z.roll(m // 2, 0), z), x.shape))
                from_ = (torch.arange(m, device=device)[:, None] + torch.from_numpy(np.random.RandomState(3).randint(1, m, (m, 64))).to(device)) % m
                read_(f"others|{q}", join(torch.where(at, z[from_, torch.arange(64, device=device)[None]], z), x.shape))
        log(key, n, "read")
    out = path.places(f"{id_set}|0.0")
    unfamiliar = {k[5:]: v for k, v in out.items() if k.startswith("into ")}
    if a.mixed:
        with open(f"{OUT}/relations/{key}.json") as f:
            done = json.load(f)
        done["sets"].update(unfamiliar)
        save(done, f"relations/{key}.json")
        for n, *_ in sets[1:]:
            log(f"   {n:20s} into the in-distribution images", np.round([unfamiliar[f"{n}|{q}"]["p"] for q in SHARES], 2))
        return
    save(dict(id=id_set, shares=SHARES, sets={k: v for k, v in out.items() if not k.startswith(("other", "into "))}), f"compose/{key}.json")
    whole = {k.replace(id_set + "|", "moved|"): v for k, v in out.items() if k.startswith(("other", id_set + "|"))}
    save(dict(id=id_set, shares=SHARES, sets=whole | unfamiliar), f"relations/{key}.json")
    P = {n: np.array([out[f"{n}|{q}"]["p"] for q in SHARES]) for n in ("other", "others", *[s[0] for s in sets])}
    p0 = P[id_set]
    p1 = p0[-1]
    ks = np.linspace(1, 10, 901)
    rms = lambda e: round(float(np.sqrt(np.mean(np.square(e)))), 3)
    k = float(ks[int(np.argmin([np.sum((p0 - p1 * (1 - intact(q_, k))) ** 2) for k in ks]))])
    log(key, "p1", round(p1, 2), "r", round(k, 2), "moved", np.round(p0, 2), "rms", rms(p0 - p1 * (1 - intact(q_, k))))
    told = p1 * (1 - intact(q_, k) - q_**k * (q_ > 0))
    log("   other ", np.round(P["other"], 2), "told", np.round(told, 2), "rms", rms(P["other"] - told))
    log("   others", np.round(P["others"], 2), "rms", rms(P["others"] - p1 * (1 - intact(q_, k))))
    every = []
    for n, *_ in sets[1:]:
        told = p1 * (1 - (1 - P[n][0] / p1) * (1 - p0 / p1))
        every.append((P[n] - told)[1:])
        log(f"   {n:20s}", np.round(P[n], 2), "told", np.round(told, 2), "rms", rms(every[-1]), "R2", round(out[f"{n}|0.0"]["r2"], 2))
    log(key, "product, all sets: rms", rms(np.concatenate(every)))


if __name__ == "__main__":
    main()
