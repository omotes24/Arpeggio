"""Trains the small eye of a model (arpeggio/eye.py).

    python scripts/train_eye.py --model edmc10                      -> $ARPEGGIO_ROOT/ckpt/eye/<model>.pt
    python scripts/train_eye.py --model edmc10 --see dpceleba --images 2000000 --through 0 --out FILE        an eye that has seen only the images of another model

The network itself gives the answers.  First (--images) the eye learns the first map of the 8 x 8 stage and the strengths of the blocks before it, for training
images and broken versions of them, with fresh noise.  Then (--through) its map goes through the stage, whose weights stay as they are, and what Arpeggio reads there
is learned as well.  Every error is measured in units of the variance of what is learned.  An answer of the network is used three times; the weights are averaged
over the last steps.
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from arpeggio import data
from arpeggio.eye import Eye, broken, replace_eye
from arpeggio.network import Stop, compile_block, describe, list_blocks, output, side, strength

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=data.KEYS)
p.add_argument("--images", type=int, default=6_000_000, help="how many it sees")
p.add_argument("--through", type=int, default=2_000_000, help="and how many more while what is read in the stage is learned as well")
p.add_argument("--see", default="", help="it sees the training images of this model instead of those of its own (experiments/chimera.py)")
p.add_argument(
    "--widths",
    default="",
    help="channels of its three stages; default: a quarter, a half and all of the largest number of channels of the 8 x 8 stage",
)
p.add_argument("--start", default="", help="weights after the first part")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

USES, KEPT = 3, 12_000 * 32**2  # how often an answer is used; pixels of the images whose answers are kept at a time
torch.backends.cudnn.benchmark = True
torch.manual_seed(a.seed)
device, config, start = torch.device(a.device), data.CONFIG[a.model], time.time()
file = a.out or f"{data.CKPT}/eye/{a.model}.pt"
os.makedirs(os.path.dirname(file), exist_ok=True)
images = torch.from_numpy(np.array(data.array(data.CONFIG[a.see or a.model]["train"]))).to(device)
images = images[..., None] if images.ndim == 3 else images
size, colours, sigma = images.shape[1], images.shape[3], data.noise_level(config["noise"])
batch, at_once = (400, 400) if size == 32 else (200, 100)  # images of a step; images that go through the network itself together
room = KEPT // (size**2 * batch) + 1  # batches that are kept

den, net = data.network(a.model, device)
net.to(memory_format=torch.channels_last)
names, resolution, channels = list_blocks(den, net, data.to_tensor(images[:2].cpu().numpy(), device))
first, end = resolution.index(8), next(b for b in range(resolution.index(8), len(names)) if resolution[b] == 16 and side(names[b]) == "decoder")
above, stage = ([b for b in part if resolution[b] > 1] for part in (range(first), range(first, end)))  # a map of one place is not read
modules, caught, heard = dict(net.named_modules()), {}, {}
tell, loud = torch.compile(describe, dynamic=False), torch.compile(strength, dynamic=False)
for name in names[: stage[-1] + 1]:
    compile_block(modules[name])


def watch(modules, store, last):
    """keeps the first map of the stage and, up to the block `last`, the numbers that Arpeggio reads"""

    def hook_of(b):
        def hook(module, inputs, out):
            h = output(out)
            if b == first:
                store["map"] = h.float()
            if last > first and b in stage:
                u, w, z = tell(h)
                if resolution[b] == 8:
                    part = 0 if side(names[b]) == "encoder" else 2
                    store.setdefault(part, []).append(u)
                    store.setdefault(part + 1, []).append(w)
                store.setdefault("z", []).append(z)
            if b == last:
                raise Stop()

        return hook

    return [modules[names[b]].register_forward_hook(hook_of(b)) for b in range(first, last + 1)]


def collected(store):
    """the parts of the position, then the strengths"""
    return [torch.cat(store[k], 1) for k in range(4) if k in store] + ([torch.stack(store["z"], 1)] if "z" in store else [])


gate = modules["conv_in" if "conv_in" in modules else names[0]]
gate.register_forward_pre_hook(lambda module, inputs: caught.__setitem__("input", inputs[0].float()))
for b in above:
    modules[names[b]].register_forward_hook(lambda module, inputs, out: caught.setdefault("above", []).append(loud(output(out))))


@torch.no_grad()
def answer(x):
    """the noisy image, what the network gives to its first block, the first map of the stage, the strengths of the blocks before it, what is read in the stage"""
    if len(x) > at_once:
        return [torch.cat(q) for q in zip(*[answer(c) for c in x.split(at_once)])]
    caught.clear()
    y = (x + sigma * torch.randn_like(x)).contiguous(memory_format=torch.channels_last)
    try:
        den(y, sigma)
    except Stop:
        pass
    return [y, caught["input"][:, :colours], caught["map"], torch.stack(caught["above"], 1), *collected(caught)]


def some_images():
    return broken(images[torch.randint(0, len(images), (batch,), device=device)].permute(0, 3, 1, 2).float() / 127.5 - 1)


most = max(channels[b] for b in stage)
widths = tuple(int(c) for c in a.widths.split(",")) if a.widths else (most // 4, most // 2, most)
model = Eye(colours, size, channels[first], len(above), widths).to(device).to(memory_format=torch.channels_last)
print(f"{a.model}: {len(images)} images; the eye: {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M parameters, channels {widths}", flush=True)


def settle(model, inputs, batches=20):
    """the statistics of the batch normalizations belong to the weights of the steps, not to their average: they are taken anew"""
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # the mean over all batches
    model.train()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(batches):
            model(inputs[torch.randint(0, len(inputs), (batch,), device=device)].float().contiguous(memory_format=torch.channels_last))
    model.eval()


def learn(count, rate, through):
    """count images; through: what is read in the stage is learned as well"""
    hooks = watch(modules, caught, stage[-1] if through else first)
    with torch.no_grad():  # the variances, over 20 batches
        some = [answer(some_images())[2:] for _ in range(20)]
        maps, strengths, *numbers = [torch.cat([s[k].float() if k else s[k].half() for s in some]).float() for k in range(len(some[0]))]
        unit, middle, spread = maps.var((0, 2, 3)).clamp_min(1e-12), strengths.mean(0), strengths.var(0)
        units = [q.var(0).mean().expand(q.shape[1]) for q in numbers[:-1]] + [
            q.var(0) for q in numbers[-1:]
        ]  # a part of the position: its mean variance
        del maps, numbers, some
        if through:  # the strengths are learned in units of their spread; the file has them as they are
            model.tell.weight.div_(spread.sqrt()[:, None])
            model.tell.bias.sub_(middle).div_(spread.sqrt())
    if through:
        den2, net2 = data.network(a.model, device)
        net2.to(memory_format=torch.channels_last)
        replace_eye(net2, names, resolution, model)
        modules2 = dict(net2.named_modules())
        for b in stage[1:]:
            compile_block(modules2[names[b]])
        watch({**modules2, names[first]: model}, heard, stage[-1])
    model.told = None
    average, steps, model.apart = copy.deepcopy(model).eval(), count // batch, not through
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(0.9, 0.99), weight_decay=0.05)
    scaler, left = torch.amp.GradScaler("cuda"), 1
    kept = [torch.cat(q) for q in zip(*[[r.half() for r in answer(some_images())] for _ in range(room)])]
    for i in range(steps):
        if i % USES == 0:  # a new batch takes the place of the oldest
            at = (i // USES % room) * batch
            for q, r in zip(kept, answer(some_images())):
                q[at : at + batch] = r.half()
        rows = torch.randint(0, room * batch, (batch,), device=device)
        noisy, x, true, strengths, *numbers = [q[rows].float() for q in kept]
        for group in optimizer.param_groups:
            group["lr"] = rate * min(1, (i + 1) / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * i / steps))
        with torch.autocast("cuda", dtype=torch.float16):
            if through:
                heard.clear()
                try:
                    den2(noisy.contiguous(memory_format=torch.channels_last), sigma)
                except Stop:
                    pass
                guess = heard["map"]
            else:
                guess = model(x.contiguous(memory_format=torch.channels_last))
        on_map = ((guess.float() - true).pow(2).mean((0, 2, 3)) / unit).mean()
        on_told = (model.told.float() - (strengths - middle) / spread.sqrt()).pow(2).mean()
        errors = [((g.float() - t).pow(2).mean(0) / s).mean() for g, t, s in zip(collected(heard), numbers, units)] if through else []
        loss = on_map + on_told + (sum(errors[:-1]) / len(errors[:-1]) + errors[-1] if errors else 0)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - min(0.9995, (i + 1) / (i + 10)))
        if i % 50 == 0:
            now = np.array([float(e) for e in (on_map, on_told, *errors)])
            left = now if i == 0 else 0.9 * left + 0.1 * now
        if (i + 1) % (steps // 20) == 0 or i == steps - 1:
            settle(average, kept[1])
            print(
                f"{(i + 1) * batch:>10,} images: {left.round(4)} of the variance unexplained (map, strengths before the stage, parts of the position, strengths), {time.time() - start:.0f}s",
                flush=True,
            )
            weights = {k: v.clone() for k, v in average.state_dict().items()}
            weights["tell.weight"], weights["tell.bias"] = (
                weights["tell.weight"] * spread.sqrt()[:, None],
                weights["tell.bias"] * spread.sqrt() + middle,
            )
            torch.save(
                dict(
                    weights=weights,
                    blocks=len(above),
                    colours=colours,
                    size=size,
                    channels=channels[first],
                    widths=widths,
                    names=names,
                    resolution=resolution,
                ),
                file + ".tmp",
            )
            os.replace(file + ".tmp", file)
    for h in hooks:
        h.remove()


if a.start:
    model.load_state_dict(torch.load(a.start, map_location=device, weights_only=True)["weights"])
else:
    learn(a.images, 3e-3, through=False)
if a.through:
    model.load_state_dict(torch.load(file if not a.start else a.start, map_location=device, weights_only=True)["weights"])
    learn(a.through, 5e-4, through=True)
