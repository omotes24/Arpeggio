"""3 x 3 convolutions of small maps as products of waves (Section 5, Appendix H).

A map of 8 x 8 places with a border of zeros is one period of a map of 9 x 9 places: one border on the right and one below serve the other two sides as well.
A convolution of periodic maps is a product for every wave (discrete Fourier transform):  Y_f = X_f K_f.  Of the 81 waves one is constant, the others are 40 pairs
of a cosine and a sine, and the product of a pair is one of complex numbers,

    (a + i b) (c + i e) = (k1 - k3) + i (k1 + k2),      k1 = (a + b) c,   k2 = a (e - c),   k3 = b (c + e).

So a convolution of C into C' channels takes 1 + 3 x 40 = 121 products with matrices of C x C' instead of 64 x 9 = 576.  The transform is orthogonal, so that
rounding errors do not grow.  The same holds for 4 x 4 places (37 products instead of 144).  With 2 x 2 places or one, a convolution is written as one matrix
(16 products instead of 36, and 1 instead of 9).

Between two such products an image needs one kernel (`step`): back to the places, normalization, SiLU, and to the waves again.  It sees all places of a few
channels at once, which is also what the reading of a block needs (Eqs. 1 to 3).

    Residual, Attention, Balanced      the blocks of the five models, made from the descriptions in fast.py
    Stage                              the last stage of the small eye, whose maps have 8 x 8 places as well
"""

import math

import torch
import triton
import triton.language as tl

SLOTS = 64  # channels that one program of the kernel takes
ROWS = {1: 1, 2: 1, 4: 64, 8: 128}  # for the number of places in a row: the products of a convolution, filled up to a power of two


def pairs(H):
    """the waves (rows, columns) of a map of H x H places with its border, one of f and -f, without the constant one"""
    L = H + 1
    return [(f, g) for f in range(L) for g in range(L) if (0, 0) < (f, g) <= (-f % L, -g % L)] if H > 2 else []


def number(H):
    """of the products that a convolution takes"""
    return 1 + 3 * len(pairs(H))


def tables(H, device):
    """[rows, H H] in half precision: the transform (constant wave; a + b, a, b of every pair) and the way back from k1, k2, k3"""
    waves, L = pairs(H), H + 1
    if not waves:
        return (torch.ones(1, 1, device=device, dtype=torch.half),) * 2
    places = torch.tensor([(p, q) for p in range(H) for q in range(H)]).double()
    angle = 2 * math.pi / L * torch.tensor(waves).double() @ places.T
    c, s, one, rest = (
        math.sqrt(2) / L * angle.cos(),
        -math.sqrt(2) / L * angle.sin(),
        torch.full((1, H * H), 1 / L).double(),
        torch.zeros(ROWS[H] - number(H), H * H).double(),
    )
    return tuple(torch.cat(q).half().to(device).contiguous() for q in ([one, c + s, c, s, rest], [one, c + s, s, -c, rest]))


def products(weight, H):
    """[number(H), C, C'] in half precision: c for the constant wave and all pairs, then e - c, then c + e; weight [C', C, 3, 3].  Up to 2 x 2 places: [H H C, H H C'],
    from the values at all places to those of the convolution"""
    w = weight.detach().double()
    if H <= 2:
        places = [(p, q) for p in range(H) for q in range(H)]
        return torch.cat([torch.cat([w[:, :, p - r + 1, q - s + 1].T for r, s in places], 1) for p, q in places]).half().contiguous()
    a = torch.arange(-1, 2, device=w.device).double()
    f = 2 * math.pi / (H + 1) * torch.tensor([(0, 0), *pairs(H)], device=w.device).double()
    angle = f[:, 0, None, None] * a[None, :, None] + f[:, 1, None, None] * a[None, None, :]
    c, e = (torch.einsum("oiab,pab->pio", w, t) for t in (angle.cos(), angle.sin()))
    return torch.cat([c, (e - c)[1:], (c + e)[1:]]).half().contiguous()


@triton.jit
def step(
    waves_in, map_a, map_b, rate_of_place, into, back, add, scale, shift, short, waves_out, map_out, last_out, v, peaks,
    n, C, Ca, D, at_u, at_w, columns, at_p, waves, eps, gain, of_a, of_b, of_this, of_short, limit,
    P: tl.constexpr, ROWS: tl.constexpr, CHANNELS: tl.constexpr, GROUP: tl.constexpr, SLOT: tl.constexpr, SLOTS: tl.constexpr,
    FROM_WAVES: tl.constexpr, JOIN: tl.constexpr, RATE_IN: tl.constexpr, ADD: tl.constexpr, SHORT: tl.constexpr, RATE_SHORT: tl.constexpr, LIMIT: tl.constexpr,
    WRITE: tl.constexpr, READ: tl.constexpr, PEAK: tl.constexpr, NORM: tl.constexpr, SCALE: tl.constexpr, SILU: tl.constexpr, RELU: tl.constexpr, LAST: tl.constexpr, TO_WAVES: tl.constexpr,
):  # fmt: skip
    """One image, a few channels, all P places.  A map comes from its waves, or from memory (JOIN: two maps, one after the other); then, each if asked for:
    a constant for every channel is added, the shortcut is added, the map is written, read (u, w and the logarithms of the largest distances; PEAK: only the last),
    normalized in groups of channels, scaled and shifted, SiLU or ReLU, written, and transformed into its waves."""
    k, i = tl.program_id(0), tl.program_id(1)
    p, r, slot = tl.arange(0, P), tl.arange(0, ROWS), tl.arange(0, SLOTS)
    ch, ok = k * CHANNELS + slot // SLOT * GROUP + slot % SLOT, slot % SLOT < GROUP
    place = i * P + p
    if FROM_WAVES:
        x = tl.load(waves_in + (r[:, None] * n + i) * C + ch[None, :], mask=ok[None, :] & (r[:, None] < waves), other=0.0)
        y = tl.dot(tl.load(back + r[None, :] * P + p[:, None]), x, out_dtype=tl.float32)
    else:
        if JOIN:
            y = tl.load(map_a + place[:, None] * Ca + ch[None, :], mask=ok[None, :] & (ch[None, :] < Ca), other=0.0).to(tl.float32) * of_a
            y += (
                tl.load(map_b + place[:, None] * (C - Ca) + ch[None, :] - Ca, mask=ok[None, :] & (ch[None, :] >= Ca), other=0.0).to(tl.float32) * of_b
            )
        else:
            y = tl.load(map_a + place[:, None] * C + ch[None, :], mask=ok[None, :], other=0.0).to(tl.float32)
        if RATE_IN:
            y = y * tl.load(rate_of_place + place)[:, None]
    if ADD:
        y += tl.load(add + ch, mask=ok, other=0.0)[None, :]
    if SHORT:
        x = tl.load(short + place[:, None] * C + ch[None, :], mask=ok[None, :], other=0.0).to(tl.float32)
        if RATE_SHORT:
            x = x * tl.load(rate_of_place + place)[:, None]
        y = y * of_this + x * of_short
    if LIMIT:
        y = tl.minimum(tl.maximum(y, -limit), limit)
    if WRITE:
        tl.store(map_out + place[:, None] * C + ch[None, :], y.to(tl.float16), mask=ok[None, :])
    if (READ or PEAK) or NORM:
        m, square = tl.sum(y, axis=0) / P, tl.sum(y * y, axis=0) / P
    if READ:
        x = m / tl.math.sqrt(tl.maximum(square - m * m, 1e-20))
        size = tl.abs(x)
        u = tl.math.log(size + tl.math.sqrt(size * size + 1))
        tl.store(v + i * D + at_u + ch, tl.where(x < 0, -u, u), mask=ok)
        tl.store(v + i * D + at_w + ch, 0.5 * tl.math.log(square), mask=ok)
    if READ or PEAK:
        far = tl.math.log(tl.maximum(tl.maximum(tl.max(y, axis=0) - m, m - tl.min(y, axis=0)), 1e-10))
        tl.store(peaks + i * columns + at_p + k, tl.sum(tl.where(ok, far, 0.0), axis=0))
    if NORM:
        middle, power = (
            tl.sum(tl.reshape(m, (SLOTS // SLOT, SLOT)), axis=1) / GROUP,
            tl.sum(tl.reshape(square, (SLOTS // SLOT, SLOT)), axis=1) / GROUP,
        )
        rate = 1 / tl.math.sqrt(power - middle * middle + eps)
        middle = tl.reshape(tl.broadcast_to(middle[:, None], (SLOTS // SLOT, SLOT)), (SLOTS,))
        rate = tl.reshape(tl.broadcast_to(rate[:, None], (SLOTS // SLOT, SLOT)), (SLOTS,))
        y = (y - middle[None, :]) * rate[None, :]
    if SCALE:
        y = y * tl.load(scale + ch, mask=ok, other=0.0)[None, :] + tl.load(shift + ch, mask=ok, other=0.0)[None, :]
    if SILU:
        y = y / (1 + tl.math.exp(-y)) * gain
    if RELU:
        y = tl.maximum(y, 0.0)
    if LAST:
        tl.store(last_out + place[:, None] * C + ch[None, :], y.to(tl.float16), mask=ok[None, :])
    if TO_WAVES:
        x = tl.dot(tl.load(into + r[:, None] * P + p[None, :]), y.to(tl.float16), out_dtype=tl.float32)
        tl.store(waves_out + (r[:, None] * n + i) * C + ch[None, :], x.to(tl.float16), mask=ok[None, :] & (r[:, None] < waves))


@triton.jit
def one_over_length(x, out, C, WIDE: tl.constexpr):
    """for one place of one image: 1 / (1e-4 + root of the mean square over the channels)"""
    at, ch = tl.program_id(0), tl.arange(0, WIDE)
    y = tl.load(x + at * C + ch, mask=ch < C, other=0.0).to(tl.float32)
    tl.store(out + at, 1 / (1e-4 + tl.math.sqrt(tl.sum(y * y, axis=0) / C)))


@triton.jit
def attend(qkv, bias, out, C, rate, P: tl.constexpr, WIDE: tl.constexpr, CHUNKS: tl.constexpr, BIAS: tl.constexpr, UNIT: tl.constexpr):
    """one head of one image with P places: the values, averaged with softmax(q k' rate); every row of qkv holds the queries, then the keys, then the values of all heads"""
    h, i = tl.program_id(0), tl.program_id(1)
    p, j = tl.arange(0, P), tl.arange(0, WIDE)
    at = (i * P + p[:, None]) * 3 * C + h * WIDE * CHUNKS + j[None, :]
    w = tl.zeros((P, P), tl.float32)
    for s in tl.static_range(CHUNKS):
        a, b = tl.load(qkv + at + s * WIDE), tl.load(qkv + at + C + s * WIDE)
        if BIAS:
            a += tl.load(bias + (h * CHUNKS + s) * WIDE + j)[None, :]
            b += tl.load(bias + C + (h * CHUNKS + s) * WIDE + j)[None, :]
        if UNIT:
            a, b = a.to(tl.float32), b.to(tl.float32)
            a = (a / (1e-4 + tl.math.sqrt(tl.sum(a * a, axis=1) / WIDE))[:, None]).to(tl.float16)
            b = (b / (1e-4 + tl.math.sqrt(tl.sum(b * b, axis=1) / WIDE))[:, None]).to(tl.float16)
        if P >= 16:
            w += tl.dot(a, tl.trans(b), out_dtype=tl.float32)
        else:
            w += tl.sum(a.to(tl.float32)[:, None, :] * b.to(tl.float32)[None, :, :], axis=2)
    w = w * rate
    w = tl.math.exp(w - tl.max(w, axis=1)[:, None])
    w = w / tl.sum(w, axis=1)[:, None]
    for s in tl.static_range(CHUNKS):
        c = tl.load(qkv + at + 2 * C + s * WIDE)
        if BIAS:
            c += tl.load(bias + 2 * C + (h * CHUNKS + s) * WIDE + j)[None, :]
        if UNIT:
            c = c.to(tl.float32)
            c = (c / (1e-4 + tl.math.sqrt(tl.sum(c * c, axis=1) / WIDE))[:, None]).to(tl.float16)
        if P >= 16:
            y = tl.dot(w.to(tl.float16), c, out_dtype=tl.float32)
        else:
            y = tl.sum(w[:, :, None] * c.to(tl.float32)[None, :, :], axis=1)
        tl.store(out + (i * P + p[:, None]) * C + (h * CHUNKS + s) * WIDE + j[None, :], y.to(tl.float16))


class Kernels:
    """what the blocks share: the tables of the waves, the place where the readings go, and the calls of the kernels.  Maps are [n, places, C] in half precision"""

    def __init__(self, device, reads):
        """reads: for every map that is read (side, places in a row, channels), in the order of the pass; side 0 encoder, 1 decoder.  Of maps with 8 x 8 places
        u and w are read, of all maps the strength"""
        self.device, self.tables = device, {}
        self.nothing, self.no_map = torch.zeros(1, device=device), torch.zeros(1, device=device, dtype=torch.half)
        size = [sum(c for s, H, c in reads if s == side and H == 8) for side in (0, 1)]
        parts = [c // SLOTS for _, _, c in reads]
        self.D, self.columns, self.where, seen, column = 2 * sum(size), sum(parts), [], [0, 0], 0
        for (s, H, c), k in zip(reads, parts):
            u = 2 * size[0] * s + seen[s]
            self.where.append(dict(at_u=u, at_w=u + size[s], at_p=column))
            seen[s], column = seen[s] + (c if H == 8 else 0), column + k
        self.channels = torch.tensor([c for _, _, c in reads], device=device).float()
        self.of_block = torch.repeat_interleave(torch.arange(len(reads)), torch.tensor(parts)).to(device)

    def begin(self, n):
        self.n, self.v, self.peaks, self.turn = n, torch.empty(n, self.D, device=self.device), torch.empty(n, self.columns, device=self.device), 0

    def strengths(self):
        """[n, maps]: the mean over the channels of the logarithm of the largest distance"""
        return torch.zeros(self.n, len(self.channels), device=self.device).index_add_(1, self.of_block, self.peaks) / self.channels

    def map(self, H, C):
        return torch.empty(self.n, H * H, C, device=self.device, dtype=torch.half)

    def spectrum(self, H, C):
        return torch.empty(number(H), self.n, C, device=self.device, dtype=torch.half)

    def step(self, H, C, read=False, group=0, **k):
        """step(...) with everything that is not named left out"""
        if H not in self.tables:
            self.tables[H] = tables(H, self.device)
        slot = 2 ** math.ceil(math.log2(group)) if group else SLOTS
        group = group or SLOTS
        channels = SLOTS // slot * group
        where = dict(at_u=0, at_w=0, at_p=0)
        if read:
            where, self.turn = self.where[self.turn], self.turn + 1
        given = lambda name: name in k and k[name] is not None
        z, e, one = self.nothing, self.no_map, lambda name, value=1.0: k[name] if given(name) else value
        step[(C // channels, self.n)](
            one("waves_in", e), one("map_a", e), one("map_b", e), one("rate_of_place", z), *self.tables[H], one("add", z), one("scale", z), one("shift", z), one("short", e),
            one("waves_out", e), one("map_out", e), one("last_out", e), self.v, self.peaks,
            n=self.n, C=C, Ca=one("Ca", C), D=self.D, columns=self.columns, waves=number(H), eps=one("eps", 0.0), gain=one("gain"), of_a=one("of_a"), of_b=one("of_b"), of_this=one("of_this"),
            of_short=one("of_short"), limit=one("limit"), **where, P=H * H, ROWS=ROWS[H], CHANNELS=channels, GROUP=group, SLOT=slot, SLOTS=SLOTS, FROM_WAVES=given("waves_in"), JOIN=given("map_b"),
            RATE_IN=k.get("rate_in", False), ADD=given("add"), SHORT=given("short"), RATE_SHORT=k.get("rate_short", False), LIMIT=given("limit"), WRITE=given("map_out"),
            READ=read and H == 8, PEAK=read and H != 8, NORM=given("eps"), SCALE=given("scale"), SILU=k.get("silu", False), RELU=k.get("relu", False), LAST=given("last_out"), TO_WAVES=given("waves_out"),
        )  # fmt: skip


def flat(v):
    return v.detach().float().reshape(-1).contiguous()


def matrix(conv):
    """[C, C'] of a 1 x 1 convolution, for maps whose channels lie next to each other"""
    return conv.weight.detach().float()[:, :, 0, 0].T.contiguous()


class Attention:
    """x + projection of the attended values, times a factor (EDM, improved-diffusion, diffusers); or mixed with x (EDM2)"""

    def __init__(self, kernels, qkv, proj, heads, order, norm=None, factor=1.0, mix=None, limit=None):
        self.kernels, self.heads, self.factor, self.mix, self.limit = kernels, heads, factor, mix, limit
        C = proj.weight.shape[0]
        c, index = C // heads, torch.arange(3 * C, device=qkv.weight.device).view([dict(h=heads, c=C // heads, q=3)[k] for k in order])
        index = index.permute([order.index(k) for k in "qhc"]).reshape(-1)  # the queries of all heads, their keys, their values
        self.wide = min(c, 64)
        assert c % 64 == 0 or c in (8, 16, 32)
        self.C, self.chunks, self.rate = C, c // self.wide, 1 / math.sqrt(c)
        self.qkv, self.proj = matrix(qkv)[:, index].half().contiguous(), matrix(proj).half().contiguous()
        self.bias = None if qkv.bias is None else flat(qkv.bias)[index].half().contiguous()
        self.add = None if proj.bias is None else flat(proj.bias)
        self.norm = None if norm is None else dict(group=C // norm.groups, eps=norm.eps, scale=flat(norm.w), shift=flat(norm.b))

    def __call__(self, x, y, read):
        """x: the map, y: the normalized map"""
        g, C = self.kernels, self.C
        H = math.isqrt(x.shape[1])
        values = g.map(H, C)
        attend[(self.heads, g.n)](
            y.view(-1, C) @ self.qkv,
            g.no_map if self.bias is None else self.bias,
            values,
            C,
            self.rate,
            P=H * H,
            WIDE=self.wide,
            CHUNKS=self.chunks,
            BIAS=self.bias is not None,
            UNIT=self.mix is not None,
        )
        out, s = g.map(H, C), self.mix
        this, short = (self.factor, self.factor) if s is None else (s / math.sqrt((1 - s) ** 2 + s**2), (1 - s) / math.sqrt((1 - s) ** 2 + s**2))
        g.step(
            H,
            C,
            map_a=(values.view(-1, C) @ self.proj).view(-1, H * H, C),
            add=self.add,
            short=x,
            of_this=this,
            of_short=short,
            limit=self.limit,
            map_out=out,
            read=read,
        )
        return out


class Residual:
    """norm, SiLU, 3 x 3, norm with the noise level, SiLU, 3 x 3, plus the shortcut, times a factor (EDM, improved-diffusion, diffusers); then the attention"""

    def __init__(self, kernels, b, H, attention=None):
        """b: fast.Residual; H: places in a row"""
        self.H, self.kernels, self.factor, self.C, self.C_in = H, kernels, b.factor, b.conv0.weight.shape[0], b.conv0.weight.shape[1]
        self.k0, self.k1 = products(b.conv0.weight, H), products(b.conv1.weight, H)
        self.add0 = flat(b.conv0.bias) + (0 if b.before is None else flat(b.before))
        self.add1 = flat(b.conv1.bias) + (0 if b.skip is None or b.skip.bias is None else flat(b.skip.bias))
        self.skip = None if b.skip is None else matrix(b.skip).half().contiguous()
        self.norm0, self.norm1 = (
            dict(group=k.w.numel() // k.groups, eps=k.eps, scale=flat(k.w), shift=flat(k.b), silu=True) for k in (b.norm0, b.norm1)
        )
        self.attention = attention

    def _convolved(self, a, k):
        """what goes into the next kernel, from what the last one has written"""
        if self.H > 2:
            return dict(waves_in=torch.bmm(a, k))
        return dict(map_a=(a.view(len(a), -1) @ k).view(len(a), self.H**2, -1))

    def __call__(self, x, other, read):
        """x: the map; other: None, or a map that is joined to it"""
        g, H, C, C_in = self.kernels, self.H, self.C, self.C_in
        out, room = ("waves_out", g.spectrum) if H > 2 else ("last_out", g.map)
        a = room(H, C_in)
        g.step(H, C_in, map_a=x, map_b=other, Ca=x.shape[2], **{out: a}, **self.norm0)
        b, a = self._convolved(a, self.k0), a if C == C_in else room(H, C)
        g.step(H, C, add=self.add0, **b, **{out: a}, **self.norm1)
        b = self._convolved(a, self.k1)
        if self.skip is not None:
            Ca = x.shape[2]
            short = x.view(-1, Ca) @ self.skip[:Ca]
            if other is not None:
                short.addmm_(other.view(-1, C_in - Ca), self.skip[Ca:])
            x = short.view(-1, H * H, C)
        out, ends = g.map(H, C), dict(add=self.add1, short=x, of_this=self.factor, of_short=self.factor, **b)
        if self.attention is None:
            g.step(H, C, map_out=out, read=read, **ends)
            return out
        y = g.map(H, C)
        g.step(H, C, map_out=out, last_out=y, **ends, **self.attention.norm)
        return self.attention(out, y, read)


class Balanced:
    """the block of EDM2"""

    def __init__(self, kernels, b, joined=None):
        """b: fast.Balanced; joined: channels of the two maps that are joined before it"""
        self.kernels, self.encoder, self.C, self.C_in = kernels, b.encoder, b.conv0.weight.shape[0], b.conv0.weight.shape[1]
        self.k0, self.k1 = products(b.conv0.weight, 8), products(b.conv1.weight, 8)
        self.gain, self.zero, self.limit = flat(b.gain), torch.zeros_like(flat(b.gain)), b.clip
        t = b.t
        self.this, self.short = t / math.sqrt((1 - t) ** 2 + t**2), (1 - t) / math.sqrt((1 - t) ** 2 + t**2)
        self.of_a, self.of_b, skip = 1.0, 1.0, None if b.skip is None else matrix(b.skip)
        if joined:
            c = math.sqrt(sum(joined) / 0.5) / 2
            self.of_a, self.of_b = c / math.sqrt(joined[0]), c / math.sqrt(joined[1])
            skip = torch.cat([skip[: joined[0]] * self.of_a, skip[joined[0] :] * self.of_b])
        self.skip = None if skip is None else skip.half().contiguous()
        self.attention = Attention(kernels, b.qkv, b.proj, b.heads, "hcq", mix=b.s, limit=b.clip) if b.heads else None

    def __call__(self, x, other, read):
        g, C, C_in, more = self.kernels, self.C, self.C_in, {}
        if self.skip is not None:
            Ca = x.shape[2]
            short = x.view(-1, Ca) @ self.skip[:Ca]
            if other is not None:
                short.addmm_(other.view(-1, self.skip.shape[0] - Ca), self.skip[Ca:])
            short = short.view(-1, 64, C)
        else:
            short = x
        if self.encoder:
            x, more["rate_of_place"] = short, torch.empty(g.n, 64, device=g.device)
            one_over_length[(g.n * 64,)](x, more["rate_of_place"], C, WIDE=2 ** math.ceil(math.log2(C)))
        a, b, silu = g.spectrum(8, C_in), g.spectrum(8, C), dict(silu=True, gain=1 / 0.596)
        g.step(8, C_in, map_a=x, map_b=other, Ca=x.shape[2], of_a=self.of_a, of_b=self.of_b, rate_in=self.encoder, waves_out=a, **silu, **more)
        torch.bmm(a, self.k0, out=b)
        a = a if C == C_in else g.spectrum(8, C)
        g.step(8, C, waves_in=b, scale=self.gain, shift=self.zero, waves_out=a, **silu)
        torch.bmm(a, self.k1, out=b)
        out, last = g.map(8, C), self.attention is None
        g.step(
            8,
            C,
            waves_in=b,
            short=short,
            of_this=self.this,
            of_short=self.short,
            rate_short=self.encoder,
            limit=self.limit if last else None,
            map_out=out,
            read=read and last,
            **more,
        )
        return out if last else self.attention(out, out, read)


class Stage:
    """blocks of a ResNet at 8 x 8 places, whose normalizations are part of the convolutions; the first one halves the number of places in every direction"""

    def __init__(self, kernels, blocks):
        """blocks: [((weight, bias, stride) of the first convolution, of the second, of the shortcut or None)]"""
        self.kernels, self.C, self.half = kernels, blocks[0][0][0].shape[0], blocks[0][0]
        w, b, _ = blocks[0][2]
        self.skip = (w[:, :, 0, 0].T.contiguous(), flat(blocks[0][1][1]) + flat(b))
        self.steps = [
            (products(w, 8), None if k == 0 and i == 1 else flat(b), i)
            for k, block in enumerate(blocks)
            for i, (w, b, _) in enumerate(block[:2])
            if (k, i) != (0, 0)
        ]

    def __call__(self, x):
        """x [n, C / 2, 16, 16], channels last -> [n, 64, C]"""
        g, C, one = self.kernels, self.C, (1, 1)
        h = torch.cudnn_convolution_relu(x, self.half[0], self.half[1], (2, 2), one, one, 1).permute(0, 2, 3, 1).reshape(g.n, 64, C)
        short = (x[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, C // 2) @ self.skip[0]).view(g.n, 64, C)
        a, b = g.spectrum(8, C), g.spectrum(8, C)
        g.step(8, C, map_a=h, waves_out=a)
        for k, (weight, bias, second) in enumerate(self.steps):
            torch.bmm(a, weight, out=b)
            out = g.map(8, C) if second else None
            g.step(
                8,
                C,
                waves_in=b,
                add=self.skip[1] if bias is None else bias,
                short=short if second else None,
                relu=True,
                last_out=out,
                waves_out=None if k == len(self.steps) - 1 else a,
            )
            short = out if second else short
        return short
