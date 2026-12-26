"""The small eye (Sections 4.6 and 5, Appendix H).

The eye is everything before the 8 x 8 stage of a network: it reads the parts of an image, and the stage finds the relations between them.  The first
three stages of a ResNet-18, whose maps have 32 x 32, 16 x 16 and 8 x 8 places, can take its place.  They learn (scripts/train_eye.py) to hand on the
first map of the stage and to tell the strengths of the blocks that they replace; the stage itself stays as it is.  They see training images and versions
of them with a broken arrangement, nothing else: no label, no out-of-distribution image, no weights from elsewhere.

    eye = Eye(colours, size, channels, blocks, widths)     image -> first map of the 8 x 8 stage; eye.told [n, blocks]: the strengths of the blocks before it
    replace_eye(net, names, resolution, eye)               puts it in the place of the blocks before the stage; the pass ends with the stage
    broken(x)                                              what it sees while it learns
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .network import OF_THE_INPUT, Stop, side


class Basic(nn.Module):
    """the block of a ResNet-18"""

    def __init__(self, c, d, stride=1):
        super().__init__()
        self.conv0, self.norm0 = nn.Conv2d(c, d, 3, stride, 1, bias=False), nn.BatchNorm2d(d)
        self.conv1, self.norm1 = nn.Conv2d(d, d, 3, 1, 1, bias=False), nn.BatchNorm2d(d)
        self.skip = None
        if stride > 1 or c != d:
            self.skip, self.norm_skip = nn.Conv2d(c, d, 1, stride, bias=False), nn.BatchNorm2d(d)

    def forward(self, x):
        h = self.norm1(self.conv1(F.relu(self.norm0(self.conv0(x)))))
        return F.relu(h + (x if self.skip is None else self.norm_skip(self.skip(x))))

    def fuse(self):
        self.conv0, self.norm0 = fuse_conv_bn_eval(self.conv0, self.norm0), nn.Identity()
        self.conv1, self.norm1 = fuse_conv_bn_eval(self.conv1, self.norm1), nn.Identity()
        if self.skip is not None:
            self.skip, self.norm_skip = fuse_conv_bn_eval(self.skip, self.norm_skip), nn.Identity()


def mean_and_deviation(h):
    """of every channel of a map, over the map"""
    h = h.float()
    m = h.mean((2, 3))
    return [m, ((h * h).mean((2, 3)) - m * m).clamp_min(1e-6).sqrt()]


class Eye(nn.Module):
    """x [n, C, H, H] -> [n, channels, 8, 8], and eye.told [n, blocks], read from the mean and the standard deviation of every channel of its three maps.
    As usual for images of 32 x 32 pixels the first convolution is 3 x 3 with stride 1, without pooling; stride 2 for 64 x 64"""

    def __init__(self, colours, size, channels, blocks, widths):
        super().__init__()
        self.colours, self.told, self.apart = colours, None, False  # apart: what is told of the strengths does not change the maps
        entrance = [nn.Conv2d(colours, widths[0], 3, size // 32, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()]
        self.blocks = nn.ModuleList([nn.Sequential(*entrance, Basic(widths[0], widths[0]), Basic(widths[0], widths[0]))])
        self.blocks.extend(nn.Sequential(Basic(a, b, 2), Basic(b, b)) for a, b in zip(widths, widths[1:]))
        self.tell, self.out = nn.Linear(2 * sum(widths), blocks), nn.Conv2d(widths[-1], channels, 1)

    def forward(self, x):
        x, numbers = x[:, : self.colours].to(self.out.weight.dtype), []
        for block in self.blocks:
            x = block(x)
            numbers += mean_and_deviation(x.detach() if self.apart else x)
        self.told = self.tell(torch.cat(numbers, 1))
        return self.out(x)

    def ready(self):
        """for use: the normalizations become part of the convolutions, half precision"""
        self.eval()
        first = self.blocks[0]
        self.blocks[0] = nn.Sequential(fuse_conv_bn_eval(first[0], first[1]), *first[2:])
        for m in self.modules():
            if isinstance(m, Basic):
                m.fuse()
        self.half().requires_grad_(False)
        self.tell.float()
        return self


def hand_on(x=None, *args, hidden_states=None, **kwargs):
    """in the place of a block: the input is the output (a block of diffusers also returns the maps for the skip connections)"""
    return x if hidden_states is None else (hidden_states, (hidden_states,) * 3)


def the_end(*args, **kwargs):
    """in the place of the first block after the stage"""
    raise Stop()


def replace_eye(net, names, resolution, eye):
    """the blocks before the 8 x 8 stage, its first block and what comes before them give way to the small eye; names and resolution: from list_blocks,
    of the whole network"""
    modules, first = dict(net.named_modules()), resolution.index(8)
    end = next(b for b in range(first, len(names)) if resolution[b] == 16 and side(names[b]) == "decoder")
    gate = "conv_in" if "conv_in" in modules else names[0]  # the module that gets the image
    for name in {gate, *names[: first + 1]}:
        modules[name].forward, modules[name].passed_by = hand_on, True
    net.add_module("eye", eye)
    modules[gate].forward = lambda x, *args, **kwargs: eye(x).to(x.dtype)
    modules[names[end]].forward, modules[names[end]].passed_by = the_end, True


def broken(x, generator=None):
    """images [n, C, H, W] of which one half are broken, every one in its own way: T, UD and HS each with probability 1/2, and a share of the patches, uniform
    between none and all, change places (the 8 x 8 or the 16 x 16 patches of the image).  Every image is mirrored with probability 1/2"""
    n, C, H, W = x.shape
    draw = lambda *shape: torch.rand(*shape, device=x.device, generator=generator)
    pick = lambda chosen, f: torch.where(chosen[:, None, None, None], f(x), x)
    x = pick(draw(n) < 0.5, lambda x: x.flip(3))
    some = draw(n) < 0.5
    for f in OF_THE_INPUT.values():
        x = pick(some & (draw(n) < 0.5), f)
    k = 8 if float(draw(1)) < 0.5 else 16
    s, P = H // k, k * k
    moves = draw(n, P) < draw(n, 1) * some[:, None]
    at = torch.arange(P, device=x.device).expand(n, P)
    places, order = (at + ~moves * P).argsort(1), torch.where(moves, draw(n, P), 1.0 + at).argsort(
        1
    )  # the patches that move, in order and shuffled; then the others
    where = torch.zeros_like(at).scatter_(1, places, order)
    z = x.view(n, C, k, s, k, s).permute(0, 2, 4, 1, 3, 5).reshape(n, P, C * s * s)
    z = z.gather(1, where[:, :, None].expand(-1, -1, C * s * s))
    return z.view(n, k, k, C, s, s).permute(0, 3, 1, 4, 2, 5).reshape(n, C, H, W)
