"""Gathers what the scripts have written under $ARPEGGIO_ROOT/runs into the files of this folder.

python results/collect.py [folder]        default: this folder; files whose parts are not all there are left out
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from arpeggio.data import KEYS, ROOT
from arpeggio.score import NAME

X, OTHER = f"{ROOT}/runs/experiments", f"{ROOT}/runs/other_models"
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
SNAPSHOTS = ["init"] + [f"snapshot_{m}M" for m in (1, 2, 4, 6, 8, 10)]


def load(file):
    with open(file) as f:
        return json.load(f)


def per_model(folder, name="{}", keys=KEYS):
    return lambda: {k: load(f"{X}/{folder}/{name.format(k)}.json") for k in keys}


def learning():
    out = {}
    for n in ("c000", "c050", "j100"):
        out[n] = {s: load(f"{X}/learning/{n}_{s}.json") for s in SNAPSHOTS if s != "init" or n == "c000"}
    return out


def noise():
    of = lambda kind, keys: {k: load(f"{X}/noise/{kind}_{k}_x16.json") for k in keys}
    return dict(evaluation=of("evaluation", KEYS), other_sources=of("other_sources", ["in64"]), cfs=of("cfs", ["edmc10", "in64"]))


def storage():
    out = {"cifar10": load(f"{X}/storage/cifar10.json")}
    for n, prefix in (("same", "same_"), ("same_x16", "same_x16_")):
        out[n] = {str(s): load(f"{X}/storage/{prefix}s{s}.json") for s in range(3)}
    return out


def other_models():
    """Arpeggio and its terms from run.py, CFS from cfs.py, the bound of the VAE from vae_bound.py; '<model>, 16 times the noise'"""
    out = {}
    for f in sorted(os.listdir(OTHER)):
        if f.endswith(".json") and "_cfs" not in f and "_bound" not in f:
            name = f[:-5]
            model, x16 = (name[:-4], True) if name.endswith("_x16") else (name, False)
            r, more = load(f"{OTHER}/{f}"), [f"{model}_cfs_x16"] if x16 else [f"{model}_cfs", f"{model}_bound"]
            for g in more:
                for d, v in (load(f"{OTHER}/{g}.json") if os.path.exists(f"{OTHER}/{g}.json") else {}).items():
                    r[d] = {"pairs": {n: v["pairs"][n] for n in r[NAME]["pairs"]}}
            out[model + (", 16 times the noise" if x16 else "")] = r
    return out


def relations():
    """relations.py, compose.py and foretell.py, with the evaluation images; relations_other.py and foretell.py --other for the other generative models"""
    files = sorted(f[:-5] for f in os.listdir(f"{X}/relations"))
    names = {k: f"{k}_evaluation" for k in KEYS} | {f: f for f in files if f not in KEYS and not f.endswith("_evaluation")}
    short = lambda sets: {n: [round(v["p"], 5), None if v["r2"] is None else round(v["r2"], 4)] for n, v in sets.items()}
    out = {}
    for k, name in names.items():
        mixed, moved = load(f"{X}/relations/{name}.json"), load(f"{X}/compose/{name}.json")
        out[k] = dict(id=mixed["id"], shares=mixed["shares"], mixed=short(mixed["sets"]), moved=short(moved["sets"]), auroc=load(f"{X}/foretell/{name}.json"))
    return out


def seams():
    """the five models with the evaluation images, the other generative models, and the small networks of learning.py"""
    others = sorted(f[:-5] for f in os.listdir(f"{X}/seams") if f.endswith(".json") and not f.endswith("_evaluation.json"))
    return {**per_model("seams", "{}_evaluation")(), **per_model("seams", keys=[k for k in others if k not in KEYS])()}


def chimera():
    """{what the stage was trained on: {what the eye was trained on, "own": the network as it is}}"""
    of = lambda stage: {e: load(f"{X}/chimera/{stage}_{e}.json") for e in ("own", "edmc10", "dpceleba", "l6svhn")}
    return {stage: of(stage) for stage in ("edmc10", "dpceleba", "l6svhn")}


FILES = {
    "breaks": per_model("breaks"),
    "chimera": chimera,
    "choices": per_model("choices"),
    "classes": lambda: load(f"{X}/classes.json"),
    "contamination": per_model("contamination"),
    "digits": lambda: load(f"{X}/digits.json"),
    "dinov2": lambda: load(f"{X}/dinov2.json"),
    "dose": lambda: load(f"{X}/dose.json"),
    "growth": lambda: load(f"{X}/growth.json"),
    "image_statistics": lambda: load(f"{X}/image_statistics.json"),
    "kinds": lambda: {str(s): load(f"{X}/kinds_s{s}.json") for s in range(3)},
    "law": lambda: load(f"{X}/law.json"),
    "law_eye": per_model("law", "{}_eye"),
    "learning": learning,
    "noise_x16": noise,
    "other_models": other_models,
    "processed": lambda: load(f"{X}/processed.json"),
    "relations": relations,
    "relations_learning": per_model("relations_learning", keys=["c000", "j100"]),
    "rulers": lambda: load(f"{X}/rulers.json"),
    "seams": seams,
    "settings": lambda: dict(noise_level=per_model("noise_level")(), stage=per_model("stage")()),
    "shared_benchmark": per_model("shared_benchmark", keys=["edmc10", "dpceleba"]),
    "shuffle_all": lambda: {k: {g: load(f"{X}/shuffle_all/{k}_{g}.json") for g in ("8", "16")} for k in KEYS},
    "similarity": lambda: {"1": load(f"{X}/similarity.json"), "16": load(f"{X}/similarity_x16.json")},
    "storage": storage,
    "strength": per_model("strength"),
    "terms": lambda: load(f"{X}/terms.json"),
    "terms_eye": lambda: load(f"{X}/terms_eye.json"),
    "time_per_image": lambda: {"GPU": "NVIDIA GeForce RTX 2080 Ti", **per_model("time_per_image")()},
    "train_images": per_model("train_images"),
    "width_from_position": per_model("width_from_position"),
}
for name, get in FILES.items():
    try:
        r = get()
    except FileNotFoundError as e:
        print(f"{name}: missing {e.filename.replace(ROOT, '$ARPEGGIO_ROOT')}")
        continue
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(r, f, indent=1)
print("written to", OUT)
