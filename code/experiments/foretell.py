"""How well is a set told apart?  Told from its unfamiliarity p alone (Section 4.4).

    python experiments/foretell.py --model edmc10 [--split evaluation]          -> foretell/<model>[_evaluation].json
    python experiments/foretell.py --model flow_cifar10 --other                 another generative model; after relations_other.py

The in-distribution images stand in for the unfamiliar ones: their coordinates along the axes are stretched by lambda(k)^(p/2), p = the slope of the set (law.py), and
the AUROC of the unfamiliarity of an image, b(x), is taken between them and the same images as they are.  Beside it the AUROC that was measured with the unfamiliar images.
"""

import argparse
from common import *
from law import describe_law
from on_the_path import Path


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="development")
    p.add_argument("--other", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--most", type=int, default=0)
    a = p.parse_args()
    device, out = device_of(a.gpu), {}
    path = Path(a.model, device)
    if a.other:
        sys.path.insert(0, f"{CODE}/other_models")
        from generators import MODELS, lists, load, tensor

        net, sets, batch = load(a.model, device), lists(a.model), MODELS[a.model][2]
        images = lambda arr, i: tensor(take(arr, i), device)
    else:
        net, sets, batch = reader(a.model, device, compiled=True), rows(a.split, a.model, a.most or None), 100
        images = lambda arr, i: to_tensor(take(arr, i), device)
    law, E = path.law, {}
    for n, arr, i, t in sets:
        i = list(i)[: a.most or None]
        E[n] = torch.cat([law.coordinates(path.axes.of(net(TRANSFORMS[t](images(arr, i[j : j + batch]))).v)).pow(2) for j in range(0, len(i), batch)])
    share = lambda e: (e / e.sum(1, keepdim=True)).double().mean(0)
    of = lambda e: (e @ law.log_factor / e.sum(1)).cpu().numpy()
    home = sets[0][0]
    own = of(E[home])
    fit = describe_law(law, {n: (share(e), np.zeros(1)) for n, e in E.items()}, home, path.variance)
    for n, *_ in sets[1:]:
        q = fit[n]["p"]
        f = q * law.log_factor
        told = of(E[home] * (f - f.max()).exp())
        out[n] = dict(p=q, r2=fit[n]["r2"], told=auroc(-own, -told), measured=auroc(-own, -of(E[n])))
        log(f"   {n:24s} p {q:5.2f}  R2 {fit[n]['r2']:.2f}  told {out[n]['told']:.1f}  measured {out[n]['measured']:.1f}")
    d = np.array([v["told"] - v["measured"] for v in out.values()])
    log(a.model, a.split, "rms", round(float(np.sqrt((d**2).mean())), 1), "mean", round(float(d.mean()), 1))
    save(out, f"foretell/{a.model}{'' if a.split == 'development' else '_' + a.split}.json")


if __name__ == "__main__":
    main()
