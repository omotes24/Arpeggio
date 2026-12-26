"""Time per image of Arpeggio, CFS and CFS-kNN, from the uint8 image to the score, all in half precision (Section 6).

    python experiments/time_per_image.py --model edmc10 [--eye FILE]       -> time_per_image/<model>.json: {detector: {batch: {'median' | 'smallest': milliseconds}}}

In one session, in turn, 9 rounds; training images as inputs.  The machine was shared, so the paper gives the smallest value over the rounds and over the numbers of
images that are judged together (--batches), as the mean over the five models.  Every detector is treated alike: the small operations of its blocks are fused
(torch.compile), and its pass stops after the last block that it reads.  'Arpeggio': with the small eye of --eye (scripts/train_eye.py) and the convolutions of small maps as
products of waves (arpeggio/fast.py).  For comparison: 'without waves', with the same code as the others; 'without the small eye', with the layers of the network itself before
the stage, and 'its pass', without the score; 'measured', with widths that are measured by breaking the image that is judged as well.  --plain: without fusing.
Needs the features of the training images that are kept (scripts/extract.py --split bank), for the small eye those of extract.py --eye with --out <eye_runs>.
"""

import argparse

from common import *
from cfs import CFS, describe

from arpeggio.network import compile_block, list_blocks
from arpeggio.score import Measured

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--images", type=int, default=4800)
p.add_argument("--rounds", type=int, default=9)
p.add_argument("--plain", action="store_true")
p.add_argument("--batches", default="200,400,800,1600")
p.add_argument("--eye", default="", help="weights of the small eye")
p.add_argument("--eye_runs", default=f"{ROOT}/runs_eye")
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key, compiled = device_of(a.gpu), a.model, not a.plain
train, batches = CONFIG[key]["train"], [int(b) for b in a.batches.split(",")]
images = np.ascontiguousarray(take(train, kept(len(array(train)))[: a.images]))
two = to_tensor(images[:2], device)

net, training = reader(key, device, compiled=compiled), stored("bank", 0, key, "bank")
bank = Bank(training, device, compiled=compiled)
bank_measured = Bank(training, device, effect=Measured, compiled=compiled)
del training

cfs = CFS(key, device)
cfs.den, cfs.net = data.network(key, device, fp16=True)
cfs.modules = dict(cfs.net.named_modules())
cfs.fit(cfs.features(take(train, kept(len(array(train)))), 17))
generator, maps = torch.Generator(device=device).manual_seed(0), {}


def pieces(name):
    """the block, or its parts where a map that CFS reads comes out inside it"""
    inside, module = any(b.startswith(name + ".") for b in cfs.blocks), cfs.modules[name]
    if not inside and not isinstance(module, torch.nn.ModuleList):
        return [name]
    return [q for child, _ in module.named_children() for q in pieces(f"{name}.{child}")]


def keep(name):
    def hook(module, inputs, out):
        maps[name] = describe(output(out))
        if len(maps) == len(cfs.blocks):
            raise Stop()

    return hook


if compiled:
    for block in list_blocks(cfs.den, cfs.net, two)[0]:
        for name in pieces(block):
            compile_block(cfs.modules[name])
for name in cfs.blocks:
    cfs.modules[name].register_forward_hook(keep(name))


def arpeggio_score(x):
    return sum(bank.terms(net(to_tensor(x, device)))[:3]).cpu()


def measured(x):
    return sum(bank_measured.terms(net(to_tensor(x, device), measure=True))[:3]).cpu()


def only_the_pass(x):
    return net(to_tensor(x, device)).z.cpu()


def standardized(x):
    maps.clear()
    x = to_tensor(x, device)
    try:
        cfs.den(x + cfs.sigma * torch.randn(x.shape, generator=generator, device=device), cfs.sigma)
    except Stop:
        pass
    return (torch.cat([maps[n] for n in cfs.blocks], 1) - cfs.mean) / cfs.std


def cfs_diagonal(x):
    return -torch.stack([part.mean(1) for part in (standardized(x) ** 2).split(cfs.widths, 1)]).mean(0).cpu()


def cfs_knn(x):
    return -torch.cdist(standardized(x).float(), cfs.bank).topk(10, 1, largest=False)[0].mean(1).cpu()


detectors, seconds = {"without the small eye": arpeggio_score, "its pass": only_the_pass, "measured": measured, "CFS": cfs_diagonal, "CFS-kNN": cfs_knn}, {}
if a.eye:
    from arpeggio.fast import Fast

    small = reader(key, device, eye=a.eye, compiled=compiled)
    small_bank = Bank(Reading.load(f"{a.eye_runs}/features/bank/s0/{key}/bank.npz"), device, compiled=compiled)
    fast, places_and_colours = Fast(reader(key, device, eye=a.eye), small_bank), lambda x: x if x.ndim == 4 else x[..., None]
    detectors["without waves"] = lambda x: sum(small_bank.terms(small(to_tensor(x, device)))[:3]).cpu()
    detectors[NAME] = lambda x: fast(torch.from_numpy(places_and_colours(x)).to(device, non_blocking=True)).cpu()


def ready(f, batch):
    """False where the images do not fit into the memory together"""
    try:
        for _ in range(3):
            f(images[:batch])
        return True
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return False


with torch.no_grad():
    for batch in batches:
        now = {name: f for name, f in detectors.items() if ready(f, batch)}
        log("batch", batch, "ready", list(now))
        for _ in range(a.rounds):
            for name, f in now.items():
                torch.cuda.synchronize()
                begin, count = time.perf_counter(), len(images) // batch * batch
                for i in range(0, count, batch):
                    f(images[i : i + batch])
                seconds.setdefault(name, {}).setdefault(batch, []).append(1000 * (time.perf_counter() - begin) / count)
out = {name: {b: {"median": float(np.median(t)), "smallest": min(t)} for b, t in v.items()} for name, v in seconds.items()}
save(out, f"time_per_image/{'plain_' if a.plain else ''}{key}.json")
for name, v in out.items():
    log(
        key,
        torch.cuda.get_device_name(device),
        f"{name:22s}",
        "smallest",
        round(min(t["smallest"] for t in v.values()), 4),
        {b: [round(t["smallest"], 4), round(t["median"], 4)] for b, t in v.items()},
        "ms",
    )
