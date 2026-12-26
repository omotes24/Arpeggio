"""Prints the tables of the paper from the result files of this folder.

    python results/tables.py              all tables
    python results/tables.py main law     some of them: main times pairs terms law other_laws dose rulers strength other_models times16
                                          contamination shared sources exchanged shuffled matched storage choices train_images breaks
                                          processed unused noise stage width_from_position relations seams eyes learning_relations small_eye

AUROC in %, FPR95 in %.  'far', 'way' and 'unfamiliar' are the three terms of Arpeggio: how many training images lie near the image, lean
as far to the side of the lost relations, and are as unfamiliar.  '-p': p(x) itself.  'measured': widths that are measured by breaking the images
that are judged as well.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "Arpeggio"
KEYS = ["edmc10", "l6svhn", "dpceleba", "in64", "fmnist"]
HEAD = ["CIFAR-10", "SVHN", "CelebA", "ImageNet-64", "FashionMNIST"]
FOUR = ["in64_ninco", "in64_inaturalist", "in64_textures", "in64_openimage_o"]
TERMS = ["far", "way", "unfamiliar"]


def load(name):
    with open(f"{HERE}/{name}.json") as f:
        return json.load(f)


def mean(values):
    return float(np.mean(list(values)))


def show(title, head, rows, digits=1):
    print(f"\n{title}")
    text = [[""] + head] + [[n] + [f"{x:.{digits}f}" if isinstance(x, float) else str(x) for x in v] for n, *v in rows]
    widths = [max(len(r[i]) for r in text if i < len(r)) for i in range(max(map(len, text)))]
    for r in text:
        print("  " + r[0].ljust(widths[0]) + "".join("  " + x.rjust(w) for x, w in zip(r[1:], widths[1:])))


def fastest(v):
    """milliseconds per image of one detector and one model: the smallest over the rounds and over the numbers of images that are judged together"""
    return min(b["smallest"] for b in v.values())


def main():
    m, s, c, e, t = load("main"), load("small_eye"), load("comparison_500"), load("small_eye_500"), load("time_per_image")
    row = lambda n, v: [n, *v["auroc_per_id"].values(), v["auroc"], v["fpr95"], v["upside_down"]]
    head = HEAD + ["mean", "FPR95", "upside down"]
    show("Comparison with prior detectors, 2,000 images per set", head, [row(n, m[n]) for n in ("CFS", "CFS-kNN")] + [row(NAME, s[NAME])])
    b = s[NAME]
    print(f"\n  {NAME} {b['auroc']:.2f}, 95 % interval {b['interval'][0]:.2f} to {b['interval'][1]:.2f}")
    names = ("NLL", "IC (PNG)", "IC (JPEG2000)", "TT", "MSMA-type", "DiffPath", "GEPC", "EigenScore")
    show("The same, 500 images per set", head, [row(n, c[n]) for n in names] + [row(NAME, e[NAME])])
    show(f"The parts of {NAME}", head, [row(n, s[n]) for n in (*TERMS, "position", "width", NAME)])
    ms = lambda d: mean(fastest(t[k][d]) for k in KEYS)
    print("\n  ms per image on a", t["GPU"] + ":", ", ".join(f"{d} {ms(d):.3f}" for d in t[KEYS[0]]))


def times():
    t = load("time_per_image")
    out = [[d, *[fastest(t[k][d]) for k in KEYS], mean(fastest(t[k][d]) for k in KEYS)] for d in t[KEYS[0]]]
    show(f"Milliseconds per image on a {t['GPU']}", HEAD + ["mean"], out, 3)


def small_eye():
    s, m, u, w = load("small_eye"), load("main"), load("small_eye_unused"), load("unused_sets")
    row = lambda n, v: [n, *v["auroc_per_id"].values(), v["auroc"], v["fpr95"], v["upside_down"]]
    out = [row("without the small eye", m[NAME]), *[row(d, s[d]) for d in (*TERMS, NAME)]]
    show("The small eye before the stage of every model, and the terms with it, 2,000 images per set", HEAD + ["mean", "FPR95", "upside down"], out, 2)
    show(
        "The same, sets that were not used while the method was made",
        ["AUROC", "FPR95"],
        [[n, v["auroc"], v["fpr95"]] for n, v in (("without the small eye", w[NAME]), (NAME, u[NAME]))],
        2,
    )
    a, b = load("law"), load("law_eye")
    d = [b[k]["sets"][n]["p"] - v["p"] for k in KEYS for n, v in a[k]["sets"].items() if v["r2"] is not None and n in b[k]["sets"]]
    print(
        f"\n  p of {len(d)} sets with the small eye minus p with the layers of the network itself: mean {mean(d):.3f}, root mean square {float(np.sqrt(np.mean(np.square(d)))):.3f}"
    )


def terms():
    r, e, out = load("terms"), load("terms_eye"), []
    others = [k for k in r if k not in KEYS and not k.endswith("_x16")]
    for c in r[KEYS[0]]:
        if c != "median share":
            of = lambda d, keys, i: mean(mean(v[i] for v in d[k][c].values()) for k in keys)
            out.append([c, of(e, KEYS, 0), of(e, KEYS, 1), of(r, others, 0), of(r, others, 1)])
    show("The three counts, alone and together", ["five models", "FPR95", f"{len(others)} others", "FPR95"], out)
    show("Median share of the in-distribution test images", TERMS[1:], [[k, *[(e if k in KEYS else r)[k]["median share"][t] for t in TERMS[1:]]] for k in KEYS + others], 3)


def of_law(r):
    return [r["p"], r["r2"], r["explained"], r["of_images"][1]]


def law():
    r = load("law")
    out = [[f"{name}, {s}", *of_law(v)] for k, name in zip(KEYS, HEAD) for s, v in r[k]["sets"].items() if v["r2"] is not None]
    show("Unfamiliarity p of every set, fit of lambda_k^p, share of the divergence explained, median of p(x)", ["p", "R2", "explained", "p(x)"], out, 2)
    a, b = r["in64"]["sets"], r["in64_jpeg"]["sets"]
    out = [[s, a[s]["p"], a[s]["r2"], b[s]["p"], b[s]["r2"]] for s in b if b[s]["r2"] is not None]
    show("ImageNet-64 on two scales: training images without their relations, and training images saved as JPEG", ["p", "R2", "p, JPEG", "R2"], out, 2)


def other_laws():
    r = load("law")
    out = [
        [f"{k}, {s}", *of_law(v)]
        for k in r
        if k not in KEYS and k != "in64_jpeg" and not k.endswith("_10000")
        for s, v in r[k]["sets"].items()
        if v["r2"] is not None
    ]
    show("The law in the other generative models", ["p", "R2", "explained", "p(x)"], out, 2)


def dose():
    r, out = load("dose"), []
    for s in r[KEYS[0]]["sets"]:
        if s.startswith(("dose", "patch", "break", "contrast")):
            out.append([s, *[r[k]["sets"][s]["p"][1] if s in r[k]["sets"] else "-" for k in KEYS]])
    show("Median p(x) of in-distribution images that were changed", HEAD, out, 2)


def width_from_position():
    r, out = load("width_from_position"), []
    for k, name in zip(KEYS, HEAD):
        first = next(iter(r[k]["agreement"]))
        others = [n for n in r[k]["agreement"] if n != first]
        middle = lambda i: float(np.median([r[k]["relative"][n][i] for n in others]))
        row = [mean(r[k]["unexplained"]), r[k]["agreement"][first], float(np.median([r[k]["agreement"][n] for n in others]))]
        out.append([name, r[k]["kept_variance_all"], *row, middle(0), middle(1)])
    head = ["variance kept", "share left", "agreement ID", "agreement OOD", "OOD, measured", "OOD, from the position"]
    show("Signal axes, and the width from the position: share of the squared displacement that is left, rank correlation, width", head, out, 2)


def pairs():
    m, e, names = load("main"), load("small_eye"), ("CFS", "CFS-kNN", *TERMS, NAME)
    for key, name in zip(KEYS, HEAD):
        rows = [[s, *[x for d in names for x in (e if d in e else m)[d]["pairs"][key][s]]] for s in e[NAME]["pairs"][key]]
        show(f"Every pair, in-distribution {name}", [x for d in names for x in (d, "FPR95")], rows)


def rulers():
    r, out = load("rulers"), []
    of = lambda n: [mean(v[0] for v in r[n][k].values()) for k in KEYS]
    for n in r:
        if not n.endswith(", all"):
            out.append([n, *of(n), mean(of(n)), mean(of(f"{n}, all")) if f"{n}, all" in r else "-"])
    show("The same positions with other rulers: how many are near alone, and all three counts", HEAD + ["mean", "all three"], out)


def strength():
    r, out = load("strength"), []
    percent = lambda x: 100 * (np.exp(x) - 1)
    for k, name in zip(KEYS, HEAD):
        last, c = [percent(v[-1]) for v in r[k]["sets"].values()], r[k]["cosine"]
        out.append([name, float(percent(r[k]["transposed"][0])), float(percent(r[k]["transposed"][-1])), min(last), max(last)])
        out[-1] += [f"{x:.2f}" for x in (mean(c[s] for s in r[k]["sets"]), c["contrast"], c["patches"])]
    head = ["transposed, first", "transposed, last", "OOD, last, from", "to", "cosine, OOD", "half contrast", "patches moved"]
    show("Strength of the first and the last block: change in %", head, out)


def groups(name):
    if name.startswith("adm_imagenet"):
        return {"four sets": ("ninco", "inaturalist", "textures", "openimage_o"), "far": ("inaturalist", "textures", "openimage_o")}
    if name.startswith(("edm2_512", "dit")):
        return {"near": ("ssb_hard", "ninco"), "far": ("inaturalist", "textures", "openimage_o")}
    return {"mean": None}


def model_value(r, detector, sets, i=0):
    if detector not in r:
        return "-"
    return mean(v[i] for s, v in r[detector]["pairs"].items() if sets is None or s in sets)


def other_models():
    r, out, head = load("other_models"), [], ["CFS", "CFS-kNN", "position", "far", "way", "-p", NAME]
    for n in r:
        if "times" not in n:
            v = {**r[n], "CFS": r[n].get("CFS", r[n].get("likelihood bound"))}  # VAE: the likelihood bound in the column of CFS
            v = {d: x for d, x in v.items() if x}
            for g, sets in groups(n).items():
                out.append([f"{n}, {g}", *[model_value(v, d, sets) for d in head], *[model_value(v, d, sets, 1) for d in ("CFS", "CFS-kNN", NAME)]])
    show("Other generative models; VAE: CFS = likelihood bound", head + ["FPR95 CFS", "CFS-kNN", NAME], out)


def times16():
    r, out = load("other_models"), []
    for n in r:
        more = f"{n}, 16 times the noise"
        if more in r:
            for g, sets in groups(n).items():
                out.append([f"{n}, {g}", *[model_value(r[m], d, sets) for m in (n, more) for d in ("-p", NAME)]])
    show("With 16 times the noise of the rule", ["-p", NAME, "-p x16", f"{NAME} x16"], out)


def contamination():
    r, out = load("contamination"), []
    for d in ("CFS-kNN", "position", *TERMS[:2], "-p", NAME):
        at = lambda share, case: mean(mean(v[d] for v in r[k][share][case].values()) for k in KEYS)
        out.append([d, at("0.05", "clean"), at("0.05", "mixed"), at("0.1", "mixed")])
    show("Out-of-distribution images among the training images that are kept", ["0 %", "5 %", "10 %"], out)


def shared():
    r = load("shared_benchmark")
    out = [[f"{m}, {d}", v["mean"], v["without textures"]] for m in r for d, v in r[m].items()]
    show("One model for three in-distribution data sets", ["mean of 12", "without Textures"], out)


def sources():
    r = load("noise_x16")["other_sources"]["in64"]
    out = [[n, r["-p"][n][0], v[0]] for n, v in sorted(r[NAME].items(), key=lambda x: x[1][0])]
    show("ImageNet-64 model, images from other sources, 16 times the noise", ["-p", NAME], out)


def exchanged():
    r, out, sets = load("image_statistics")["exchanged"], [], ("cifar10_test", "svhn_test", "celeba_test")
    for k, name in zip(KEYS[:3], HEAD):
        out.append([name, *[f"{r[k][s][0]:.2f} ({r[k][s][1]:.1f})" for s in sets]])
    show("The same images in three models: median of p(x) (AUROC of -p)", HEAD[:3], out)


def shuffled():
    r, out = load("shuffle_all"), []
    for d in ("-p", "way", NAME):
        for grid, case in (("8", "natural"), ("8", "shuffled"), ("16", "shuffled")):
            a = [r[k][grid][case][d][0] for k in KEYS]
            out.append([f"{d}, {case}" + (f", {grid} x {grid} patches" if case == "shuffled" else ""), *a, mean(a)])
    show("All images with shuffled patches", HEAD + ["mean"], out)


def matched():
    r, out = load("image_statistics")["matched"], []
    for s in ("none", "contrast", "png", "variation", "high frequencies"):
        a, b = ([mean(v[s][i] for v in r[k].values() if v[s][i] is not None) for k in KEYS] for i in (1, 2))
        out.append([s, *a, mean(a), mean(b)])
    show("-p after matching a statistic of the images", HEAD + ["mean", NAME], out)


def storage():
    m, n, s = load("main"), load("noise_x16")["evaluation"]["in64"], load("storage")
    again = lambda f, x, d: mean(s[f][i]["same"][x][d][0] for i in "012")
    out = []
    for x in ["in64_ssb_hard", "in64_places365", "in64_celeba_test", *FOUR]:
        out.append([x, *[m[d]["pairs"]["in64"][x][0] for d in ("CFS", "CFS-kNN", NAME)], n[NAME][x][0]])
        out[-1] += [again("same", x, d) for d in ("CFS", "CFS-kNN", NAME)] + [again("same_x16", x, NAME)]
    out += [
        ["mean of the last four", *np.mean([r[1:] for r in out[3:7]], 0).tolist()],
        ["mean of all", *np.mean([r[1:] for r in out[:7]], 0).tolist()],
    ]
    head = ["CFS", "CFS-kNN", NAME, "x16"]
    show("ImageNet-64: files as distributed | all images stored as the same JPEG", head + [f"{h}, JPEG" for h in head], out)


def choices():
    r, out = load("choices"), []
    for choice in r[KEYS[0]]:
        for other in r[KEYS[0]][choice]:
            if all(other in r[k][choice] for k in KEYS):
                out.append([f"{choice}: {other}", *[mean(r[k][choice][other][i] for k in KEYS) for i in (0, 1)]])
    show("The choices, replaced one at a time (development images)", ["AUROC", "FPR95"], out, 2)


def train_images():
    r, out = load("train_images"), []
    for n in ("50", "100", "500", "1000", "5000", "10000", "all"):
        v = [r[k][n if n in r[k] else max(r[k], key=lambda x: 1e9 if x == "all" else int(x))][NAME] for k in KEYS]
        out.append([n, *[x[0] for x in v], mean(x[0] for x in v), mean(x[1] for x in v)])
    show("Number of training images", HEAD + ["mean", "FPR95"], out)


def breaks():
    r, out = load("breaks"), []
    for b in r[KEYS[0]]:
        there = [k for k in KEYS if b in r[k]]
        of = lambda q: mean(r[k][b][q][0] for k in there)
        out.append([b, *[r[k][b]["-p"][0] if b in r[k] else "-" for k in KEYS], *[of(q) for q in ("-p", "far", "way", NAME)]])
    show("One break alone: -p; the means of -p, far, way and all three", HEAD + ["-p", "far", "way", "all three"], out)


def processed():
    r, m, head = load("processed"), load("main"), ["CFS-kNN", "far", "way", "-p", NAME]
    kinds = dict.fromkeys(n.split(", ")[1] for n in r if n.startswith("CIFAR-10-C"))
    of = lambda c: [mean(v[d] for n, v in r.items() if n.startswith(f"CIFAR-10-C, {c}, ")) for d in head]
    out = [[c, *of(c)] for c in kinds]
    out += [["mean of the 15", *np.mean([x[1:] for x in out], 0).tolist()]]
    out += [[n, *[r[n][d] for d in head]] for n in ("CIFAR-10.1", "stl10_test")]
    out += [["cifar100_test", *[m[d]["pairs"]["edmc10"]["cifar100_test"][0] for d in head]]]
    show("Processed images of CIFAR-10 and images from other sources", head, out)


def unused():
    r, e, head = load("unused_sets"), load("small_eye_unused"), ["CFS", "CFS-kNN", "position", NAME]
    r = {d: (e if d in e else r)[d] for d in head}
    out = [[f"{k}, {s}", *[x for d in head for x in r[d]["pairs"][k][s]]] for k in KEYS[:4] for s in r[NAME]["pairs"][k]]
    out += [["mean", *[x for d in head for x in (r[d]["auroc"], r[d]["fpr95"])]]]
    show("Sets that were not used while the method was made", [x for d in head for x in (d, "FPR95")], out)


def noise():
    r, out = load("settings")["noise_level"], []
    for m in r[KEYS[0]]:
        a, f = ([r[k][m][NAME][i] for k in KEYS] for i in (0, 1))
        out.append([f"{m} x", *a, mean(a), mean(f)])
    show("The noise level, development images", HEAD + ["mean", "FPR95"], out)
    r, m, out = load("noise_x16")["evaluation"], load("main"), []
    for d in (NAME, "-p"):
        out.append([f"{d}, rule", *m[d]["auroc_per_id"].values(), m[d]["auroc"], m[d]["fpr95"]])
    for d in (NAME, "-p"):
        a, f = ([mean(v[i] for v in r[k][d].values()) for k in KEYS] for i in (0, 1))
        out.append([f"{d}, 16 x", *a, mean(a), mean(f)])
    show("16 times the noise, evaluation images", HEAD + ["mean", "FPR95"], out)


def stage():
    r = load("settings")["stage"]
    out = [[f"{s} x {s}", *[r[k][s][NAME][0] if s in r[k] else "-" for k in KEYS]] for s in ("4", "8", "16", "32")]
    show("The stage that is read and shuffled", HEAD, out)


def fitted(q, p):
    """r of p / p1 = 1 - (1 - q)^r, least squares"""
    grid = np.linspace(1, 8, 7001)
    return float(grid[int(np.argmin([np.sum((p - p[-1] * (1 - (1 - q) ** r)) ** 2) for r in grid]))])


def relations():
    data, out, rms = load("relations"), [], lambda e: float(np.sqrt(np.mean(np.square(e))))
    for k, v in data.items():
        q = np.array(v["shares"])
        curve = lambda part, name: np.array([v[part][f"{name}|{x}"][0] for x in v["shares"]])
        p = {m: curve("mixed", m) for m in ("moved", "other", "others")}
        p1, r = p["moved"][-1], fitted(q, p["moved"])
        told = lambda kept: p1 * (1 - (1 - q) ** r - kept * q**r * (q > 0))  # Eq. 6: kept = the share of its relations that the other image has
        sets = [n for n in dict.fromkeys(n.split("|")[0] for n in v["moved"]) if n not in ("other", "others", v["id"])]
        moved = [curve("moved", n) for n in sets]
        mixed = [curve("mixed", n) for n in sets if f"{n}|{v['shares'][-1]}" in v["mixed"]]
        a = [x["told"] - x["measured"] for x in v["auroc"].values()]
        row = [
            r,
            float(p1),
            rms(p["moved"] - told(0)),
            float(p["other"][4] / p1),
            float(told(1)[4] / p1),
            rms(p["other"] - told(1)),
            float(p["others"][-1] / p1),
        ]
        row += [len(sets), rms(np.concatenate([(s - p1 * (1 - (1 - s[0] / p1) * (1 - q) ** r))[1:] for s in moved]))]
        row += [rms(np.concatenate([(s - told(1 - s[-1] / p1))[1:-1] for s in mixed])) if mixed else "-"]
        row += [f"{sum(s[4] > s[-1] for s in mixed)} of {len(mixed)}" if mixed else "-", rms(a)]
        out.append([k, *row])
    head = ["r", "p1", "error", "half of another", "told", "error", "all from others", "sets", "moved, error", "mixed, error", "half > whole", "AUROC, error"]
    show(
        "Relations: patches that move, that come from one other image, from many images; patches of unfamiliar images that move, that are mixed into an "
        "in-distribution image (half > whole: half an unfamiliar image looks more unfamiliar than a whole one); AUROC told from p",
        head,
        out,
        3,
    )


def seams():
    data, columns, out = load("seams"), ("random", "random soft", "quarters", "quarters soft", "halves", "halves soft", "colours"), []
    small = {f"{n}, {f}": v for n in ("c000", "j100") for f, v in data[n].items()}
    others = {k: v for k, v in data.items() if k not in (*KEYS, "c000", "j100")}
    for k, v in {**{k: data[k] for k in KEYS}, **others, **small}.items():
        out.append([k, v["moved"]["p"], *[v[c]["p"] / v["moved"]["p"] for c in columns]])
    show("One half of an image from another one: p / p1, with and without seams", ["p1", *columns], out, 2)
    # one half from an unfamiliar image: h = p / p1 with the same exchange between familiar images, s = 1 - p0 / p1; what is left is (1 - h) (1 + s) / 2
    whole, out = load("relations"), []
    for k in KEYS:
        p1 = data[k]["moved"]["p"]
        for c in columns[:-1]:
            sets = [n.split("|")[0] for n in data[k] if n.endswith("|" + c)]
            p0 = np.array([whole[k]["mixed"][f"{n}|1.0"][0] for n in sets])
            told = p1 * (1 - (1 - data[k][c]["p"] / p1) * (2 - p0 / p1) / 2)
            p = np.array([data[k][f"{n}|{c}"]["p"] for n in sets])
            out.append([f"{k}, {c}", len(sets), float(np.sqrt(np.mean((p - told) ** 2))), int((p > p0).sum()), int((told > p0).sum())])
    show("One half from an unfamiliar image: error of the told p, sets that look more unfamiliar than the whole unfamiliar images", ["sets", "error", "measured", "told"], out, 3)


def eyes():
    data, stages = load("chimera"), ("edmc10", "dpceleba", "l6svhn")
    place = lambda v: mean(p for n, p in v["p"].items() if n != "cifar10_test")
    out = [[e, *[data[s][e]["edmc10"]["auroc"]["unfamiliar"] for s in stages], *[place(data[s][e]["edmc10"]) for s in stages]] for e in ("own", *stages)]
    show(
        "The eye of one model (rows) before the stage of another (columns), in-distribution CIFAR-10: AUROC of p(x) alone, mean p of nine sets",
        [*stages, *[f"p, {s}" for s in stages]],
        out,
        2,
    )


def learning_relations():
    data = load("relations_learning")
    out = [
        [f"{n}, {f}", v["p1"], v["r"], v["half"], v["all"], mean(s["p"] for k, s in v["sets"].items() if "|" not in k)]
        for n in data
        for f, v in data[n].items()
    ]
    show(
        "Relations while a network learns: p1, r, half of another image, all from others, mean p of nine unfamiliar sets",
        ["p1", "r", "half", "all", "p"],
        out,
        2,
    )


TABLES = [main, times, pairs, terms, law, other_laws, dose, rulers, strength, other_models, times16, contamination, shared, sources, exchanged]
TABLES += [shuffled, matched, storage, choices, train_images, breaks, processed, unused, noise, stage, width_from_position]
TABLES += [relations, seams, eyes, learning_relations, small_eye]
if __name__ == "__main__":
    wanted = sys.argv[1:] or [f.__name__ for f in TABLES]
    for f in TABLES:
        if f.__name__ in wanted:
            f()
