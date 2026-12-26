"""The unfamiliarity of sets of images: helper of the experiments of Section 4.

The scale, a path between two covariance matrices, is laid once with all training images that are kept (noise seed 0) and stored, runs/experiments/path/<model>.pt.
"""

from common import *
from law import describe_law, of_sets, variance_along


class Path:
    def __init__(self, key, device, read=None):
        """read(): the Reading of the training images; without it the one that scripts/extract.py has stored"""
        file = f"{OUT}/path/{key}.pt"
        if not os.path.exists(file):
            training = read() if read else stored("bank", 0, key, "bank")
            axes = Axes(training, device)
            x = axes.of(training.v)
            mean = torch.zeros_like(x)
            for b in range(training.broken.shape[1]):
                mean += axes.of(training.broken[:, b]) / training.broken.shape[1]
            law = Law(x, mean)
            os.makedirs(os.path.dirname(file), exist_ok=True)
            torch.save(
                dict(
                    mean=axes.mean,
                    axes=axes.axes,
                    columns=list(training.columns),
                    to_y=law.to_y,
                    log_factor=law.log_factor,
                    values=law.values,
                    places=law.places,
                    variance=variance_along(law),
                ),
                file,
            )
            del training, axes, law, x, mean
            torch.cuda.empty_cache()
        s = torch.load(file, map_location=device, weights_only=True)
        self.law, self.axes, self.variance = Law.__new__(Law), Axes.__new__(Axes), s["variance"]
        for k in ("to_y", "log_factor", "values", "places"):
            setattr(self.law, k, s[k])
        ends = np.cumsum([0] + s["columns"])
        self.axes.device, self.axes.mean, self.axes.axes, self.axes.sides = (
            device,
            s["mean"],
            s["axes"],
            [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])],
        )
        self.sets = {}

    @torch.no_grad()
    def add(self, name, net, x, batch=100):
        """images [n, C, H, W] in [-1, 1] that are read now: their energies along the axes, relative, averaged over the images, and p(x)"""
        w, p = 0, []
        for i in range(0, len(x), batch):
            y = self.law.coordinates(self.axes.of(net(x[i : i + batch]).v))
            e = y.pow(2)
            w = w + (e / e.sum(1, keepdim=True)).double().sum(0)
            p.append(self.law.degree(self.law.unfamiliar(y)).cpu().numpy())
        self.sets[name] = w / len(x), np.concatenate(p)

    def places(self, origin):
        """p (slope), R^2, explained share and the quartiles of p(x) of every set, against the set `origin`"""
        fit = describe_law(self.law, self.sets, origin, self.variance)
        return {n: dict(p=r["p"], r2=r["r2"], explained=r["explained"], of_images=r["of_images"]) for n, r in fit.items()}
