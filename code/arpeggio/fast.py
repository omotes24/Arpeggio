"""The network with the small eye and the three counts, written for speed (Section 5, Appendix H).

    fast = Fast(net, bank)      net: Reader with the small eye (data.reader(key, device, eye=True));  bank: the Bank read with it
    fast(images)                uint8 images [n, H, W, C] on the device -> S [n]

The same numbers as Reader and Bank.score up to rounding.  What does not depend on the image is computed once: the noise, the scales and shifts that belong to the
noise level, the normalized weights of EDM2.  The blocks at 8 x 8 places and fewer are computed as products of waves (waves.py).  The products with the training images are summed to distances and go through the knock-out tournament of Eq. 24 in one kernel: neighbours are compared
in pairs, the smaller value goes on, and every round gives one term of the mean.
"""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from . import waves
from .eye import mean_and_deviation
from .network import side


def as_half(w):
    return None if w is None else nn.Parameter(w.detach().half().clone(), requires_grad=False)


class Conv(nn.Module):
    """a convolution with fixed weights in half precision"""

    def __init__(self, weight, bias=None, stride=1):
        super().__init__()
        weight = weight[..., None] if weight.ndim == 3 else weight
        self.stride, self.pad = stride, weight.shape[-1] // 2
        self.weight, self.bias = nn.Parameter(weight.detach().half().contiguous(memory_format=torch.channels_last), requires_grad=False), as_half(
            bias
        )

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride, self.pad)


class Norm(nn.Module):
    """group normalization, times a scale and plus a shift, then SiLU (active=False: without)"""

    def __init__(self, norm, scale=None, shift=None, active=True):
        super().__init__()
        self.groups, self.eps, self.active = norm.num_groups, norm.eps, active
        w, b = norm.weight.detach().float().view(1, -1, 1, 1), norm.bias.detach().float().view(1, -1, 1, 1)
        if scale is not None:
            w, b = w * scale, b * scale + shift
        self.register_buffer("w", w)
        self.register_buffer("b", b)

    def forward(self, x):
        n, C, H, W = x.shape
        g = x.view(n, self.groups, C // self.groups, H, W).float() if x.is_contiguous() else x.reshape(n, self.groups, C // self.groups, H, W).float()
        m = g.mean((2, 3, 4), keepdim=True)
        v = (g * g).mean((2, 3, 4), keepdim=True) - m * m
        y = ((g - m) * (v + self.eps).rsqrt()).view(n, C, H, W) * self.w + self.b
        return (F.silu(y) if self.active else y).half()


class Attention(nn.Module):
    """x + projection of the attended values, times a factor"""

    def __init__(self, norm, qkv, proj, heads, order, factor=1.0):
        """order: how the 3 C channels of qkv are laid out, h head, c channel of the head, q which of the three"""
        super().__init__()
        self.norm, self.qkv, self.proj, self.heads, self.order, self.factor = Norm(norm, active=False), qkv, proj, heads, order, factor

    def forward(self, x):
        n, C, H, W = x.shape
        size = dict(h=self.heads, c=C // self.heads, q=3)
        y = self.qkv(self.norm(x)).reshape(n, *[size[k] for k in self.order], H * W)
        q, k, v = y.unbind(1 + self.order.index("q"))  # [n, heads, channels, places]
        w = (q.transpose(2, 3).float() @ k.float() / math.sqrt(size["c"])).softmax(3).half()
        return ((self.proj((v @ w.transpose(2, 3)).reshape(n, C, H, W)) + x).float() * self.factor).half()


class Residual(nn.Module):
    """norm, SiLU, 3 x 3, norm with the noise level, SiLU, 3 x 3, plus the shortcut, times a factor (EDM, improved-diffusion, diffusers).  change: "up" or "down",
    twice or half as many places in every direction before the first convolution and in the shortcut"""

    def __init__(self, norm0, conv0, before, scale, shift, norm1, conv1, skip=None, factor=1.0, change=""):
        super().__init__()
        self.norm0, self.conv0, self.norm1, self.conv1, self.skip, self.factor, self.change = (
            Norm(norm0),
            conv0,
            Norm(norm1, scale, shift),
            conv1,
            skip,
            factor,
            change,
        )
        self.before = (
            None if before is None else nn.Parameter(before.detach().float().view(1, -1, 1, 1), requires_grad=False)
        )  # added before the second norm

    def places(self, x):
        return x if not self.change else F.interpolate(x, scale_factor=2.0, mode="nearest") if self.change == "up" else F.avg_pool2d(x, 2)

    def forward(self, x):
        h = self.conv0(self.places(self.norm0(x)))
        h = self.conv1(self.norm1(h if self.before is None else h + self.before))
        x = self.places(x)
        return ((h.float() + (x if self.skip is None else self.skip(x)).float()) * self.factor).half()


class Balanced(nn.Module):
    """the block of EDM2"""

    def __init__(self, block, emb):
        super().__init__()
        fixed = lambda conv: None if conv is None else Conv(self.normalized(conv.weight))
        self.encoder, self.t, self.s, self.clip, self.heads = (
            block.flavor == "enc",
            block.res_balance,
            block.attn_balance,
            block.clip_act,
            block.num_heads,
        )
        self.conv0, self.conv1, self.skip = fixed(block.conv_res0), fixed(block.conv_res1), fixed(block.conv_skip)
        self.register_buffer("gain", ((emb.float() @ (self.normalized(block.emb_linear.weight) * block.emb_gain.float()).t()) + 1).view(1, -1, 1, 1))
        self.qkv, self.proj = fixed(block.attn_qkv), fixed(block.attn_proj)

    @staticmethod
    def normalized(w):
        """unit length times one over the square root of the number of its elements, as in MPConv"""
        w = w.detach().float()
        norm = torch.linalg.vector_norm(w, dim=list(range(1, w.ndim)), keepdim=True)
        w = w / (1e-4 + norm * math.sqrt(norm.numel() / w.numel()))
        return w / math.sqrt(w[0].numel())

    @staticmethod
    def add(a, b, t):
        return (a.float() * (1 - t) + b.float() * t) / math.sqrt((1 - t) ** 2 + t**2)

    @staticmethod
    def unit(x, dim):
        x = x.float()
        return x / (1e-4 + (x * x).mean(dim, keepdim=True).sqrt())

    def forward(self, x):
        if self.encoder:
            x = self.unit(x if self.skip is None else self.skip(x), 1).half()
        y = self.conv0((F.silu(x.float()) / 0.596).half())
        y = self.conv1((F.silu(y.float() * self.gain) / 0.596).half())
        if not self.encoder and self.skip is not None:
            x = self.skip(x)
        x = self.add(x, y, self.t)
        if self.heads:
            n, C, H, W = x.shape
            y = self.qkv(x.half()).reshape(n, self.heads, C // self.heads, 3, H * W)
            q, k, v = self.unit(y, 2).half().unbind(3)
            w = (q.transpose(2, 3).float() @ k.float() / math.sqrt(C // self.heads)).softmax(3).half()
            x = self.add(x, self.proj((v @ w.transpose(2, 3)).reshape(n, C, H, W)), self.s)
        return x.clamp(-self.clip, self.clip).half()


class Up(nn.Module):
    """every place becomes 2 x 2 places, then a convolution"""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


def torch_conv(c):
    return Conv(c.weight, c.bias, c.stride[0] if isinstance(c, nn.Conv2d) else 1)


def edm_blocks(unet, emb, first):
    """(what happens before the block: "" or a map from the encoder is joined; the block; is its map read?; is its map kept for the decoder?)"""

    def block(b):
        scale, shift = (b.affine(emb) if b.adaptive_scale else torch.cat([torch.zeros_like(b.affine(emb)), b.affine(emb)], 1)).float().chunk(2, 1)
        conv = lambda c: Conv(c.weight, c.bias)
        extra = (
            dict(before=None, scale=(scale + 1).view(1, -1, 1, 1), shift=shift.view(1, -1, 1, 1))
            if b.adaptive_scale
            else dict(before=shift, scale=None, shift=None)
        )
        change = "up" if b.conv0.up else "down" if b.conv0.down else ""
        r = Residual(
            b.norm0,
            conv(b.conv0),
            extra["before"],
            extra["scale"],
            extra["shift"],
            b.norm1,
            conv(b.conv1),
            None if b.skip is None else conv(b.skip),
            b.skip_scale,
            change,
        )
        return nn.Sequential(r, Attention(b.norm2, conv(b.qkv), conv(b.proj), b.num_heads, "hcq", b.skip_scale)) if b.num_heads else r

    names, decoder = list(unet.enc), list(unet.dec)
    encoder = [("", block(unet.enc[n]), True, True) for n in names[names.index(first) + 1 :]]
    return encoder + [
        ("join" if "block" in n else "", block(unet.dec[n]), True, False)
        for n in decoder[: next((k for k, n in enumerate(decoder) if n.startswith("16x16")), len(decoder))]
    ]


def edm2_blocks(unet, emb, first):
    names = list(unet.enc)
    encoder = [("", Balanced(unet.enc[n], emb), True, True) for n in names[names.index(first) + 1 :]]
    return encoder + [("balanced join" if "block" in n else "", Balanced(b, emb), True, False) for n, b in unet.dec.items() if n.startswith("8x8_")]


def iddpm_blocks(net, emb, first, last):
    def layer(m):
        kind = type(m).__name__
        if kind == "ResBlock":
            e = m.emb_layers(emb).float()
            scale = shift = before = None
            if m.use_scale_shift_norm:
                scale, shift = (q.view(1, -1, 1, 1) for q in e.chunk(2, 1))
                scale = scale + 1
            else:
                before = e
            skip = None if isinstance(m.skip_connection, nn.Identity) else torch_conv(m.skip_connection)
            return Residual(m.in_layers[0], torch_conv(m.in_layers[2]), before, scale, shift, m.out_layers[0], torch_conv(m.out_layers[3]), skip)
        if kind == "AttentionBlock":
            return Attention(m.norm, torch_conv(m.qkv), torch_conv(m.proj_out), m.num_heads, "hqc")
        if kind == "Downsample":
            return torch_conv(m.op)
        if kind == "Upsample":
            return Up(torch_conv(m.conv))
        raise ValueError(kind)

    whole = lambda b: nn.Sequential(*[layer(m) for m in b])
    out = [("", whole(b), True, True) for b in list(net.input_blocks)[first + 1 :]] + [("", whole(net.middle_block), True, False)]
    return out + [("join", whole(b), True, False) for b in list(net.output_blocks)[: last + 1]]


def diffusers_blocks(net, emb, first, last):
    def resnet(m):
        e = m.time_emb_proj(F.silu(emb)).float()
        return Residual(
            m.norm1,
            torch_conv(m.conv1),
            e,
            None,
            None,
            m.norm2,
            torch_conv(m.conv2),
            None if m.conv_shortcut is None else torch_conv(m.conv_shortcut),
            1 / m.output_scale_factor,
        )

    def attention(m):
        weight, bias = (torch.cat([getattr(q, k) for q in (m.to_q, m.to_k, m.to_v)]) for k in ("weight", "bias"))
        out = m.to_out[0]
        return Attention(
            m.group_norm,
            Conv(weight[..., None, None], bias),
            Conv(out.weight[..., None, None], out.bias),
            m.heads,
            "qhc",
            1 / m.rescale_output_factor,
        )

    out = []
    for b in net.down_blocks[first + 1 :]:
        steps = [nn.Sequential(resnet(r), attention(b.attentions[i])) if hasattr(b, "attentions") else resnet(r) for i, r in enumerate(b.resnets)]
        out += [("", s, i == len(steps) - 1 and not b.downsamplers, True) for i, s in enumerate(steps)]
        if b.downsamplers:
            out.append(("", torch_conv(b.downsamplers[0].conv), True, True))
    mid = net.mid_block
    layers = [resnet(mid.resnets[0])]
    for a, r in zip(mid.attentions, mid.resnets[1:]):
        layers += ([attention(a)] if a is not None else []) + [resnet(r)]
    out.append(("", nn.Sequential(*layers), True, False))
    for b in net.up_blocks[: last + 1]:
        steps = [nn.Sequential(resnet(r), attention(b.attentions[i])) if hasattr(b, "attentions") else resnet(r) for i, r in enumerate(b.resnets)]
        out += [("join", s, i == len(steps) - 1 and not b.upsamplers, False) for i, s in enumerate(steps)]
        if b.upsamplers:
            out.append(("", Up(torch_conv(b.upsamplers[0].conv)), True, False))
    return out


class Way:
    """the small eye: image -> first map of the 8 x 8 stage [n, places, C], and the strengths of the blocks that it replaces.  ReLU and the shortcut are part of the convolutions"""

    def __init__(self, eye, kernels):
        self.blocks, self.tell, self.kernels = [], eye.tell, kernels
        self.out, self.shift = waves.matrix(eye.out).half().contiguous(), eye.out.bias.detach().half()
        fixed = lambda c: (c.weight.detach().half().contiguous(memory_format=torch.channels_last), c.bias.detach().half(), c.stride)
        for block in eye.blocks:
            self.blocks.append(
                [
                    fixed(m) if isinstance(m, nn.Conv2d) else (fixed(m.conv0), fixed(m.conv1), None if m.skip is None else fixed(m.skip))
                    for m in block
                    if not isinstance(m, nn.ReLU)
                ]
            )
        self.last = waves.Stage(kernels, self.blocks.pop())  # at 8 x 8 places: as products of waves
        self.told = torch.compile(self._told, dynamic=False)

    def _told(self, *maps):
        return self.tell(torch.cat([q for h in maps for q in mean_and_deviation(h)], 1))

    def __call__(self, x):
        one, maps = (1, 1), []
        for block in self.blocks:
            for m in block:
                if torch.is_tensor(m[0]):
                    x = torch.cudnn_convolution_relu(x, m[0], m[1], m[2], one, one, 1)
                else:
                    (w, b, stride), (w1, b1, _), skip = m
                    h = torch.cudnn_convolution_relu(x, w, b, stride, one, one, 1)
                    x = torch.cudnn_convolution_add_relu(h, w1, x if skip is None else F.conv2d(x, *skip), 1.0, b1, one, one, one, 1)
            maps.append(x)
        x = self.last(x)
        maps.append(x.view(len(x), 8, 8, -1).permute(0, 3, 1, 2))
        return torch.addmm(self.shift, x.view(-1, x.shape[2]), self.out).view(len(x), 64, -1), self.told(*maps)


def places_first(x):
    """[n, C, H, H], the channels of a place next to each other in memory -> [n, H H, C]; no copy"""
    return x.permute(0, 2, 3, 1).reshape(len(x), -1, x.shape[1])


class Plain:
    """a layer that is computed as it is: what changes the number of places"""

    def __init__(self, kernels, layer):
        self.kernels, self.layer = kernels, layer

    def __call__(self, x, other, read):
        n, P, C = x.shape
        H = math.isqrt(P)
        x = places_first(self.layer(x.view(n, H, H, C).permute(0, 3, 1, 2)).contiguous(memory_format=torch.channels_last))
        if read:
            self.kernels.step(math.isqrt(x.shape[1]), x.shape[2], map_a=x, read=True)
        return x


class Pass:
    """uint8 images [n, H, W, C] -> position [n, D] and strengths [n, blocks], with one noise image for all of them"""

    def __init__(self, net):
        whole, device = net.net, net.device
        seen, modules = {}, dict(whole.named_modules())
        # one image goes through the network as it is, to catch what does not depend on the image: the factor of the input and the embedding of the noise level
        colours, first = net.shape[0], net.names[net.first + 1]
        number = lambda name: int(name.split(".")[-1])
        handles = [
            modules["eye"].register_forward_pre_hook(lambda m, args: seen.setdefault("input", args[0])),
            modules[first].register_forward_pre_hook(self._embedding(seen), with_kwargs=True),
        ]
        image = torch.linspace(-1, 1, math.prod(net.shape), device=device).view(1, *net.shape)
        net(image)
        for h in handles:
            h.remove()
        inner, emb = getattr(whole, "model", getattr(whole, "unet", whole)), seen["emb"][:1].float()
        noise = net.sigma * net.noise_image(net.shape) if net.noise else torch.zeros_like(image)
        given = seen["input"][:1, :colours].float()
        self.factor = float((given * (image + noise)).sum() / ((image + noise) ** 2).sum())
        self.noise = noise.permute(0, 2, 3, 1).contiguous()
        kind = type(inner).__name__
        with torch.no_grad():
            if kind == "SongUNet":
                steps = edm_blocks(inner, emb, "8x8_down")
            elif kind == "UNet":
                steps = edm2_blocks(inner, emb, "8x8_down")
            elif kind == "UNetModel":
                steps = iddpm_blocks(inner, emb, number(first) - 1, number(net.names[-1]))
            else:
                steps = diffusers_blocks(inner, emb, number(first) - 1, number(net.names[-1]))
            self._plan(net, modules["eye"].out.weight.shape[0], [(join, block.to(device), read, keep) for join, block, read, keep in steps])
        self.way, self.noisy = Way(modules["eye"], self.kernels), torch.compile(self._noisy, dynamic=False)

    @staticmethod
    def _embedding(seen):
        def hook(module, args, kwargs):
            seen["emb"] = args[1] if len(args) > 1 else kwargs["temb"]

        return hook

    def _plan(self, net, C, steps):
        """the steps after the first map: (is a map of the encoder joined?, the layers, is the map read?, is it kept?)"""
        x = torch.zeros(1, C, 8, 8, device=net.device, dtype=torch.half).contiguous(memory_format=torch.channels_last)
        sides = iter([0 if side(name) == "encoder" else 1 for name in net.names[net.first :]])  # of the first map and of every step that is read
        kept, reads, plans = [x], [(next(sides), 8, C)], []
        for join, block, read, keep in steps:
            joined = (x.shape[1], kept[-1].shape[1]) if join else None
            layers = []
            x = torch.cat([x, kept.pop()], 1) if join else x
            for layer in block if isinstance(block, nn.Sequential) else [block]:
                layers.append((layer, x.shape[2]))
                x = layer(x)
            kept += [x] if keep else []
            s = next(sides) if read else None
            read = read and x.shape[2] > 1  # a map of one place has no largest distance
            if read:
                reads.append((s, x.shape[2], x.shape[1]))
            plans.append((bool(join), layers, joined, read, keep))
        self.kernels = waves.Kernels(net.device, reads)
        self.steps = [(join, self._chain(layers, joined), read, keep) for join, layers, joined, read, keep in plans]

    def _chain(self, layers, joined):
        kernels, chain = self.kernels, []
        for k, (layer, H) in enumerate(layers):
            if isinstance(layer, Balanced):
                chain.append(waves.Balanced(kernels, layer, joined))
            elif isinstance(layer, Residual) and not layer.change:
                after = layers[k + 1][0] if k + 1 < len(layers) and isinstance(layers[k + 1][0], Attention) else None
                chain.append(
                    waves.Residual(
                        kernels,
                        layer,
                        H,
                        (
                            None
                            if after is None
                            else waves.Attention(kernels, after.qkv, after.proj, after.heads, after.order, after.norm, after.factor)
                        ),
                    )
                )
            elif not isinstance(layer, Attention):
                chain.append(Plain(kernels, layer))
        return chain

    def _noisy(self, images):
        return ((images.float() / 127.5 - 1 + self.noise) * self.factor).half()

    def __call__(self, images):
        kernels = self.kernels
        kernels.begin(len(images))
        x, told = self.way(self.noisy(images).permute(0, 3, 1, 2))
        kernels.step(8, x.shape[2], map_a=x, read=True)
        kept = [x]
        for join, chain, read, keep in self.steps:
            other = kept.pop() if join else None
            for k, f in enumerate(chain):
                x = f(x, other if k == 0 else None, read and k == len(chain) - 1)
            if keep:
                kept.append(x)
        return kernels.v, torch.cat([told, kernels.strengths()], 1)


def filled(x, k=16):
    """with columns of zeros up to a multiple of k: the matrix products of the GPU are several times faster for such lengths"""
    return F.pad(x, (0, -x.shape[1] % k))


SIZE = 1024  # training images that one program of the kernel takes, a power of two


@triton.jit
def knock_out(product, a_, c_, b_, d_, weight, least, part, N, PARTS: tl.constexpr, SIZE: tl.constexpr, ROUNDS: tl.constexpr):
    """for one image and SIZE training images: rho (Eq. 8, averaged over the parts), then the first rounds of the tournament (Eq. 24).  What a round adds to
    the mean goes to `part`, the smallest rho to `least`"""
    row, col = tl.program_id(0), tl.program_id(1) * SIZE + tl.arange(0, SIZE)
    n, there = tl.num_programs(0), col < N
    total = tl.zeros((SIZE,), tl.float32)
    for p in tl.static_range(PARTS):
        x = tl.load(product + (p * n + row) * N + col, mask=there, other=0.0).to(tl.float32)
        b, d = tl.load(b_ + p * N + col, mask=there, other=0.0), tl.load(d_ + p * N + col, mask=there, other=0.0)
        cosh = tl.maximum((tl.load(a_ + p * n + row) + b - x) * (tl.load(c_ + p * n + row) * d), 1.0)
        rho = tl.math.log(cosh + tl.math.sqrt(cosh * cosh - 1.0))
        total += rho * rho
    rho = tl.where(there, tl.math.sqrt(total / PARTS), float("inf"))
    mean = tl.sum(tl.where(there, rho, 0.0), axis=0) * tl.load(weight)
    for k in tl.static_range(1, ROUNDS + 1):
        rho = tl.min(tl.reshape(rho, (SIZE // 2**k, 2)), axis=1)
        mean += tl.sum(tl.where(rho < 1e30, rho, 0.0), axis=0) * tl.load(weight + k)
    at = row * tl.num_programs(1) + tl.program_id(1)
    tl.store(least + at, tl.min(rho, axis=0))
    tl.store(part + at, mean)


def last_rounds(least, part, rounds):
    """the rest of the tournament, between the winners of the first rounds; the mean over all rounds"""
    total = part.sum(1)
    while least.shape[1] > 1:
        least = F.pad(least, (0, least.shape[1] % 2), value=math.inf)
        least = least.view(len(least), -1, 2).amin(2)
        total, rounds = total + least.mean(1), rounds + 1
    return total / rounds


class Counts(nn.Module):
    """position and strengths -> S: the terms of Bank.terms, written as few sweeps over the training images"""

    def __init__(self, bank):
        super().__init__()
        self.bank, self.columns, self.breaks, self.K, self.N = bank, bank.columns, bank.effect.breaks, bank.axes.K, bank.N
        self.sides, self.axes, self.mean = bank.axes.sides, [a.contiguous() for a in bank.axes.axes], bank.axes.mean
        self.own = [filled(t[0]).contiguous() for t in bank.bank]  # the coordinates of the training images, part by part
        self.b, self.d = (torch.cat([t[k] for t in bank.bank]).contiguous() for k in (1, 2))  # [parts, N]
        self.to_y, self.maps, self.shift = (
            bank.law.to_y.contiguous(),
            filled(filled(bank.effect.maps.T).T.contiguous()).contiguous(),
            bank.effect.shift,
        )
        self.rounds, self.blocks = int(math.log2(SIZE)), -(-self.N // SIZE)
        self.weight = torch.tensor([1 / -(-self.N // 2**k) for k in range(self.rounds + 1)], device=bank.device)
        self.product = self.room = None
        self.before, self.after = (torch.compile(f, dynamic=False) for f in (self._before, self._after))

    def _before(self, v):
        """coordinates of the image on the signal axes and in y, its widths; what the kernel needs of them"""
        v = v - self.mean
        x = [v[:, part] @ a for part, a in zip(self.sides, self.axes)]
        y = torch.cat(x, 1) @ self.to_y
        moved = (filled(y.half()) @ self.maps)[:, : self.breaks * self.K].float() + self.shift
        squares = [torch.stack([q.pow(2).sum(1) for q in m.split(self.columns, 1)]) for m in moved.split(self.K, 1)]
        tau = (
            (torch.stack(squares).clamp_min(1e-9).log() * self.bank.effect.moved[..., None])
            .sum(0)
            .div(2 * self.bank.effect.moved.sum(0)[:, None])
            .exp()
        )
        return [filled(q.half()) for q in x], (torch.stack([q.pow(2).sum(1) for q in x]) + tau**2) / 2, 1 / tau, y

    def _after(self, least, part, y, z):
        s = -self.bank.d * last_rounds(least, part, self.rounds + 1).double() + self.bank.share_unfamiliar(-self.bank.law.unfamiliar(y))
        return s if self.bank.way is None else s + self.bank.share_way(-(z.double() @ self.bank.way))

    def forward(self, v, z):
        x, a, c, y = self.before(v)
        n = len(v)
        if self.product is None or self.product.shape[1] != n:
            self.product, self.room = torch.empty(len(x), n, self.N, dtype=torch.half, device=v.device), torch.empty(
                2, n, self.blocks, device=v.device
            )
        for q, t, product in zip(x, self.own, self.product):
            torch.mm(q, t.T, out=product)
        least, part = self.room
        knock_out[(n, self.blocks)](
            self.product,
            a.contiguous(),
            c.contiguous(),
            self.b,
            self.d,
            self.weight,
            least,
            part,
            self.N,
            PARTS=len(x),
            SIZE=SIZE,
            ROUNDS=self.rounds,
        )
        return self.after(least, part, y, z)


class Fast:
    def __init__(self, net, bank):
        self.network, self.counts, self.size = Pass(net), Counts(bank), 0

    @torch.no_grad()
    def __call__(self, images):
        n = len(images)
        self.size = max(self.size, n)
        if n < self.size:  # what is compiled is compiled for one size of the batch
            images = torch.cat([images, images[-1:].expand(self.size - n, *images.shape[1:])])
        return self.counts(*self.network(images))[:n]
