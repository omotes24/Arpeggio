"""The readings of arpeggio/fast.py against those of arpeggio/network.py, block by block.

python experiments/check_fast.py --model edmc10 [--eye FILE]
"""

import argparse
from common import *
from arpeggio.fast import Pass, places_first

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--eye", default="")
p.add_argument("--n", type=int, default=100)
a = p.parse_args()
device, key = device_of(0), a.model
net = reader(key, device, eye=a.eye or True)
q = take(CONFIG[key]["train"], kept(len(array(CONFIG[key]["train"])))[: a.n])
images = torch.from_numpy(np.ascontiguousarray(q if q.ndim == 4 else q[..., None])).to(device)
with torch.no_grad():
    r = net(to_tensor(q, device))
    log(key, "read", r.v.shape, r.z.shape)
    f = Pass(net)
    v, z = f(images)
    log("fast", v.shape, z.shape)
    print(
        "strengths, largest difference per block",
        [round(float(d), 4) for d in (z - r.z).abs().amax(0)],
        "of",
        [round(float(d), 2) for d in r.z.std(0)],
    )
    ends = np.cumsum([0] + list(net.columns))
    chan = {s: [net.channels[b] for b in net.stage if net.half[b] == s] for s in (0, 1)}
    for part in range(4):
        d, t = (v - r.v)[:, ends[part] : ends[part + 1]], r.v[:, ends[part] : ends[part + 1]]
        print(
            "part",
            part,
            "per block: root mean square difference over standard deviation",
            [round(float(x.pow(2).mean().sqrt() / y.std()), 5) for x, y in zip(d.split(chan[part // 2], 1), t.split(chan[part // 2], 1))],
        )
