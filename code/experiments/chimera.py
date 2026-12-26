"""Whose familiarity is it?  The eye of one model before the 8 x 8 stage of another (Section 4.6).

    python experiments/chimera.py --stage edmc10 --eye dpceleba --eye_file FILE          -> chimera/<stage>_<eye>.json
    python experiments/chimera.py --stage edmc10 --eye own                               the network as it is

The stage was trained on the images of its own model; the eye (arpeggio/eye.py), which hands on the first map of that stage, has seen only the training images of the model
--eye:  python scripts/train_eye.py --model <stage> --see <eye> --images 2000000 --through 0 --widths 64,128,256 --out FILE.  The scale of unfamiliarity
is laid with 10,000 training images of every one of the three models in turn (the in-distribution images, called home), all read with this network; then the
development images of the other sets are told from those of home by their unfamiliarity alone.  Unfamiliarity tells an image from those of home only where the
network knows the arrangement of home.
"""

import argparse
from common import *
from law import describe_law, of_sets, variance_along

HOMES = ("edmc10", "l6svhn", "dpceleba")
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--stage", required=True, choices=HOMES)
p.add_argument("--eye", required=True)
p.add_argument("--eye_file", default="", help="weights; without them the network as it is")
p.add_argument("--gpu", type=int, default=0)
p.add_argument("--kept", type=int, default=10000)
p.add_argument("--most", type=int, default=1000)
a = p.parse_args()
device = device_of(a.gpu)
net, out = reader(a.stage, device, eye=a.eye_file or None, compiled=True), {}
with torch.no_grad():
    for home in HOMES:
        training = read_images(net, take(CONFIG[home]["train"], some_kept(home, a.kept)), batch=100, training=True)
        bank = Bank(training, device)
        sets = rows("development", home, a.most)
        readings = {n: read_images(net, take(arr, i), t, batch=100) for n, arr, i, t in sets}
        s = summary({n: bank.score(r) for n, r in readings.items()}, sets[0][0])
        fit = describe_law(bank.law, of_sets(bank.law, readings, lambda r: bank.axes.of(r.v), device), sets[0][0], variance_along(bank.law))
        out[home] = dict(
            auroc={k: v[0] for k, v in s.items()},
            by_set={k: s[k][2] for k in (NAME, "unfamiliar", "far")},
            p={n: r["p"] for n, r in fit.items()},
            r2={n: r["r2"] for n, r in fit.items()},
            axes=bank.axes.columns,
        )
        log(
            "stage",
            a.stage,
            "eye",
            a.eye,
            "home",
            home,
            {k: round(v[0], 1) for k, v in s.items() if k in (NAME, "far", "unfamiliar", "position")},
            "p",
            {n: round(r["p"], 2) for n, r in fit.items() if n != sets[0][0]},
        )
        del bank, training
save(out, f"chimera/{a.stage}_{a.eye}.json")
