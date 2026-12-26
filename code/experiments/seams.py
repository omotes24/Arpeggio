"""Relations or seams?  Mixing two in-distribution images patch by patch also makes seams between neighbouring patches (Section 4.5 and a table of the appendix).

    python experiments/seams.py --model edmc10 [--split evaluation --most 2000]          -> seams/<model>[_evaluation].json
    python experiments/seams.py --model flow_cifar10 --other                             another generative model; after relations_other.py
    python experiments/seams.py --network c000 --files init,snapshot_10M                 -> seams/<network>.json, a network for CIFAR-10 while it learns

One half of every image comes from another one:

    random       64 patches, 32 of them drawn at random: one half of the 112 borders between neighbours are seams
    random soft  the same choice, the mask blurred over the width of a patch: no seams
    quarters     two of the four quarters, crosswise: 16 of the 112;     quarters soft: none
    halves       left or right half: 8 of the 112;     halves soft: none

and 'colours': all patches stay, but the mean colour of a random half of them is that of the patches at the same places of another image (as many seams as 'random').

With the five models the other half also comes from an unfamiliar image, '<set>|<pattern>'.  If the two halves of familiar images keep the share 1 - h of the
relations, and the unfamiliar image had kept the share s of its own, (1 - h) (1 + s) / 2 are left.
"""

import argparse
import torch.nn.functional as F
from common import *
from compose import moved
from on_the_path import Path
from relations import chosen, cut, join

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", default="edmc10")
p.add_argument("--other", action="store_true")
p.add_argument("--network", default="")
p.add_argument("--files", default="")
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--most", type=int, default=1000)
p.add_argument("--split", default="development")
a = p.parse_args()
device, key = device_of(a.gpu), a.model


@torch.no_grad()
def measure(read_, path, tag, x=None, batch=100):
    sets = rows(a.split, key, a.most)[1:] if x is None and not a.network else []
    if x is None:
        name, images, indices, transform = rows(a.split, key, a.most)[0]
        x = to_tensor(take(images, indices), device)
    n, H = len(x), x.shape[-1]
    other, z = x.roll(n // 2, 0), cut(x)
    w = z.roll(n // 2, 0)
    r, c = np.divmod(np.arange(64), 8)
    at = torch.from_numpy(chosen(n, 0.5, np.random.RandomState(2))).to(device).float().view(n, 1, 8, 8)
    flat = lambda m: torch.from_numpy(m.reshape(1, 1, 8, 8).astype("float32")).to(device).expand(n, 1, 8, 8)
    hard, soft = lambda m: F.interpolate(m, scale_factor=H // 8, mode="nearest"), lambda m: F.interpolate(m, size=(H, H), mode="bilinear", align_corners=False)
    C = x.shape[1]
    colour = lambda q: q.view(n, 64, C, -1).mean(3, keepdim=True)
    shifted = (z.view(n, 64, C, -1) + colour(w) - colour(z)).clamp(-1, 1).view(n, 64, -1)
    left, cross = flat(c < 4), flat((r // 4 + c // 4) % 2 == 1)
    masks = {"random": at, "halves": left, "quarters": cross}
    masks = {k + end: f(m) for k, m in masks.items() for end, f in (("", hard), (" soft", soft))}
    path.add("whole", read_, x, batch)
    path.add("moved", read_, moved(x, 1.0, np.random.RandomState(1)), batch)
    path.add("colours", read_, join(torch.where(at.view(n, 64, 1) > 0, shifted, z), x.shape), batch)
    for k, m in masks.items():
        path.add(k, read_, m * other + (1 - m) * x, batch)
    for name, images, indices, transform in sets:
        u = to_tensor(take(images, indices), device)
        u = u[torch.arange(n, device=device) % len(u)]
        path.add(f"{name}|whole", read_, u, batch)
        for k, m in masks.items():
            path.add(f"{name}|{k}", read_, m * u + (1 - m) * x, batch)
    out = path.places("whole")
    p1 = out["moved"]["p"]
    log(
        tag,
        "p1",
        round(p1, 2),
        {k: round(v["p"] / p1, 2) for k, v in out.items() if k not in ("whole", "moved") and "|" not in k},
        "R2",
        {k: round(v["r2"], 2) for k, v in out.items() if v["r2"] and "|" not in k},
    )
    for k in masks if sets else ():
        half, kept = np.array([out[f"{s[0]}|{k}"]["p"] for s in sets]), 1 - np.array([out[f"{s[0]}|whole"]["p"] for s in sets]) / p1
        told = p1 * (1 - (1 - out[k]["p"] / p1) * (1 + kept) / 2)
        log(
            f"   half an unfamiliar image, {k:13s}",
            np.round(half, 2),
            "told",
            np.round(told, 2),
            "rms",
            round(float(np.sqrt(np.mean((half - told) ** 2))), 3),
            "more unfamiliar than the whole one:",
            f"{int((half > p1 * (1 - kept)).sum())} of {len(sets)}",
        )
    return out


if a.other:
    sys.path.insert(0, f"{CODE}/other_models")
    from generators import MODELS, lists, load as load_other, tensor

    name, images, indices, transform = lists(key)[0]
    x = tensor(take(images, list(indices)[: a.most]), device)
    save(measure(load_other(key, device), Path(key, device), key, x, MODELS[key][2]), f"seams/{key}.json")
elif not a.network:
    save(measure(reader(key, device, compiled=True), Path(key, device), key), f"seams/{key}{'' if a.split == 'development' else '_' + a.split}.json")
else:
    from arpeggio.models import Denoiser, load

    folder, out = f"{ROOT}/ckpt/{a.network}", {}
    some = next(f for f in sorted(os.listdir(folder)) if f.endswith(".pt"))
    checkpoint = torch.load(f"{folder}/{some}", map_location="cpu", weights_only=False)
    images = np.sort(np.random.RandomState(0).permutation(checkpoint["train_idx"])[:10000])
    for file in a.files.split(","):
        if file == "init":
            load("own", f"{folder}/{some}", device)
            from unet import EDMNet

            torch.manual_seed(0)
            net = EDMNet(checkpoint["cfg"]).to(device).eval().requires_grad_(False)
            den = Denoiser(lambda y, sigma, net=net: net(y, sigma))
        else:
            den, net = load("own", f"{folder}/{file}.pt", device)
        read_ = Reader(den, net, to_tensor(array("cifar10_train")[:2], device), sigma_of("edmc10"))
        out[file] = measure(
            read_,
            Path(f"{a.network}_{file}", device, lambda: read_images(read_, take("cifar10_train", images), training=True)),
            f"{a.network} {file}",
        )
        save(out, f"seams/{a.network}.json")
