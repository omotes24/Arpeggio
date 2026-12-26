# Arpeggio: code and results

Code of the paper "Unfamiliarity Is the Fraction of Lost Relations". To a generative model, what is unfamiliar about an unfamiliar image is not its parts but the relations between them, and its unfamiliarity is the fraction of these relations that is lost. An arpeggio is a broken chord: every note is right, but they do not sound together.

```
arpeggio/           the detector
  network.py          one pass of a frozen network: positions and strengths of an image;
                      five ways to lose the relations                                        (3, C)
  score.py            signal axes, unfamiliarity p(x), the three counts, S(x), AUROC, FPR95  (3, 5, C to E)
  eye.py              the small eye, in the place of everything before the 8 x 8 stage       (4.6, 5, H)
  waves.py, fast.py   the same network and score, written for speed                          (5, H)
  models.py           the five generative models as denoisers D(y, sigma)
  data.py             configurations, noise level, image arrays and lists
scripts/            train_eye.py: the small eye; extract.py, score.py, evaluate.py: the main comparison
prior_detectors/    cfs.py: CFS and CFS-kNN; slower/: seven of the eight slower detectors
experiments/        the other experiments, one script each (table below)
other_models/       ADM, EDM2 (512 x 512), DiT, U-ViT, flow matching, VAE                    (6, L)
train/              the networks trained by us: diffusion, flow matching, VAE
data_prep/          from the distributed files to the image arrays
splits/             the image lists of every experiment
configs/            checkpoints, noise schedules and blocks of the five models; blocks of CFS
results/            the numbers of the paper; tables.py prints its tables from them
```

In parentheses: the sections and appendices of the paper.

## Unfamiliarity

Change the arrangement of the training images, and their parts stay as they are while the relations between the parts are lost. This multiplies the spread of the response of a frozen generative model by a factor lambda_k along every one of K axes. Images that the model has never seen, given to it as they are, are spread along the same axes by nearly lambda_k^p, with one number p for a set of images: its unfamiliarity. It is 0 for the training images and 1 for the training images without their relations; all 38 pairs of the main comparison lie in between. `experiments/law.py` measures it.

## The fraction of lost relations

A relation joins r parts of an image. Mix two images patch by patch, a share q of the patches from the second one: a relation survives if all of its parts come from the same image. Every relation that is lost multiplies the spread along axis k by the same factor, so p counts the lost ones, with p1 the value when all patches of an image have changed places:

    a share q of the patches changes places                         p / p1 = 1 - (1 - q)^r
    a share q comes from one other image, same places               p / p1 = 1 - (1 - q)^r - s q^r
    a share q of the patches of an unfamiliar image changes places  p / p1 = 1 - s (1 - q)^r

s is the share of its relations that the other, or the unfamiliar, image has from the start: 1 for a familiar image, 1 - p0 / p1 for an unfamiliar one with p = p0. r is fitted to the first line, about 3 parts; the other two have no free number. Two familiar images look most unfamiliar when they are mixed half and half, although every patch is familiar and in its right place. An image of which only half of the patches are unfamiliar looks more unfamiliar than one that is unfamiliar as a whole in 31 of the 38 pairs.

`experiments/relations.py`, `compose.py` and `relations_other.py` measure this in 16 generative models. `foretell.py` computes, from p alone, how well a set is told apart. `seams.py` shows that it is not the seams between the patches that the network sees, `relations_learning.py` when the relations appear while a network learns, and `chimera.py` where: the 8 x 8 stage finds them, not the layers before it.

## The detector

Only the stage that finds the relations is kept. Everything before the 8 x 8 stage only reads the parts, so a small network, the *small eye*, takes its place: the first three stages of a ResNet-18, trained on the training images alone to hand on what the stage expects. An image that is judged goes through the network once, as x + sigma eps, with one noise image eps for all images. Only the training images lose their relations, in five ways that change no value: at the input, rows and columns are exchanged (T), the image is turned upside down (UD), or it is shifted by half its size in both directions (HS); inside the network, the places of the feature map are shuffled at the entrance of the 8 x 8 stage (S16), or after its first block (S8).

**Position.** Every channel of the 8 x 8 stage gives two numbers, u = arsinh(m / s) and w = log sqrt(m^2 + s^2), with m the mean and s the standard deviation of its map, in four parts: u and w of the encoder, u and w of the decoder. In every part the principal axes of the training images are kept whose singular value lies above the optimal threshold for an unknown noise level (Gavish and Donoho, 2014). From here on, an image is its K coordinates x on these axes.

**Unfamiliarity of one image.** S is the covariance of the training images, C that of the training images without their relations (the mean of the five for every image). exp(H) = S^(-1/2) C S^(-1/2), and with y = S^(-1/2) x

    b(x) = y' H y / y' y.

b grows with p(x), and it is the locally most powerful test of p = 0 against p > 0. For a training image, S and C come from the others.

**Three counts.** The score is the sum of three logarithms of numbers of training images:

    S(x) = - d rhobar(x)          how many lie near x
         + log P_way(x)           how many lean at least as far to the side of the lost relations
         + log P_unfamiliar(x)    how many are at least as unfamiliar as x

The first uses the hyperbolic distance between pairs (position, width), the width being the length by which the loss of the relations would move the image, a linear function of x from least squares over the training images. The second reads the strengths of the blocks. Larger means more in-distribution. There is no weight, no ridge, no number of neighbours and no other number to choose; no out-of-distribution image is needed.

```python
import torch
from arpeggio import data
from arpeggio.fast import Fast
from arpeggio.score import Bank

device = torch.device("cuda")
# the 8 x 8 stage of the CIFAR-10 model, with its small eye (scripts/train_eye.py)
net = data.reader("edmc10", device, eye=True)

# the training images, as they are and without their relations
training = data.read(net, "cifar10_train", data.kept(50000), training=True)
bank = Bank(training, device)

# images: uint8 [n, 32, 32, 3] on the device
scores = Fast(net, bank)(images)                 # S(x), larger = more in-distribution

s = bank.score(data.read_images(net, images))    # the same numbers up to rounding, with their parts
s["Arpeggio"], -s["-p"]                          # S(x);  p(x), 0 like the training images, 1 without relations
```

Without `eye=True` the layers of the network itself stay before the stage. For another network, pass a denoiser `den(y, sigma)`, the module that holds its blocks, two sample images and sigma to `arpeggio.network.Reader`. Its blocks are found by their names (`BLOCK_NAMES` in `network.py`).

## Setup

Python 3 with the packages of `requirements.txt` and a CUDA GPU. The paper used PyTorch 2.5.1 (CUDA 12.1) on an RTX 2080 Ti (11 GB), with fp16 autocast.

Everything lives in one work folder, `$ARPEGGIO_ROOT` (default `~/arpeggio_work`):

```
$ARPEGGIO_ROOT/ckpt/     checkpoints, under the file names of configs/models.json
$ARPEGGIO_ROOT/ext/      third-party code: edm, edm2, improved-diffusion; guided-diffusion, U-ViT for the other models
$ARPEGGIO_ROOT/data/raw/  distributed files of the data sets
$ARPEGGIO_ROOT/data/npy/  image arrays, written by data_prep/
$ARPEGGIO_ROOT/runs/     what the scripts write
```

Third-party code, cloned under these names: [edm](https://github.com/NVlabs/edm) (commit 008a4e5), [edm2](https://github.com/NVlabs/edm2) (4bf8162), [improved-diffusion](https://github.com/openai/improved-diffusion) (1bc7bbb), [guided-diffusion](https://github.com/openai/guided-diffusion) (22e0df8), [U-ViT](https://github.com/baofff/U-ViT).

| in-distribution | key | checkpoint and its source | file in `ckpt/` | code |
|---|---|---|---|---|
| CIFAR-10 | `edmc10` | EDM, unconditional, VP ([file](https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-vp.pkl)) | `edm-cifar10-32x32-uncond-vp.pkl` | edm |
| SVHN | `l6svhn` | VP-SDE model of Kamkari et al. (2024): `diffusion_svhn_regretless_ixiwzx2l_final` of [dgm_ood_detection](https://github.com/layer6ai-labs/dgm_ood_detection), renamed | `layer6_svhn_vpsde.pt` | diffusers |
| CelebA | `dpceleba` | iDDPM model of [DiffPath](https://github.com/clear-nus/diffpath) (Heng et al., 2024): [`celeba_ema_0.9999_499999.pt`](https://huggingface.co/ajrheng/diffpath/resolve/main/celeba_ema_0.9999_499999.pt), renamed | `diffpath_celeba32.pt` | improved-diffusion |
| ImageNet-64 | `in64` | EDM2-XS, unconditional ([file](https://nvlabs-fi-cdn.nvidia.com/edm2/raw-snapshots/edm2-img64-xs-uncond/edm2-img64-xs-uncond-2147483-0.100.pkl)) | `edm2-img64-xs-uncond-2147483-0.100.pkl` | edm2 |
| FashionMNIST | `fmnist` | trained by us: `python train/diffusion.py --data g32_fmnist_train --out fmnist_s` | `fmnist_s/final.pt` | edm |

The public weights are used as they are; neither they nor ours are part of this repository. A network trained again will not have identical weights. EDM and EDM2 define modules of the same names, so the two kinds are never loaded in one process. The files of the other generative models are listed in `other_models/generators.py`.

## Data

Image sets are uint8 arrays `<name>.npy`, [N, H, W, 3] or [N, H, W]. `data_prep/sources.py` lists the folders of the data sets that have to be obtained by hand; the rest is downloaded.

| script | arrays |
|---|---|
| `prep_data.py`, `prep_gray.py`, `make_g32.py`, `make_synthetic.py` | 32 x 32: CIFAR-10, CIFAR-100, SVHN, CelebA, Textures, TinyImageNet, LSUN-fix, ImageNet-fix, ImageNet-32, Places365; grey: FashionMNIST, MNIST, KMNIST, Omniglot, notMNIST; noise and constant images |
| `prep_64.py` | ImageNet-64: ImageNet, SSB-hard, NINCO, iNaturalist, Textures, OpenImage-O (lists of OpenOOD v1.5), Places365, CelebA |
| `prep_newood.py`, `prep_newood3.py`, `prep_eurosat.py` | images from other sources: STL-10, Pets, Aircraft, Caltech-101, Food-101, Flowers-102, GTSRB, SST-2, EuroSAT, ... |
| `prep_256.py`, `lsun_stream.py` | 256 x 256: ImageNet and LSUN |
| `prep_unused.py` | the sets that were not used while the method was made |
| `prep_latents.py` | latents for EDM2 (512 x 512) and DiT |

`splits/<split>/<key>.json` holds rows `[set, array, indices, transform]`; the first row is the in-distribution set.

| split | images per set | used for |
|---|---|---|
| `development` | up to 1,000 | the form of the method; images that have lost a known share of their relations |
| `evaluation` | 2,000 | the main comparison |
| `evaluation_500` | 500 | the comparison with the eight slower detectors |
| `unused_sets` | 500 | 20 pairs with sets that were not used while the method was made |
| `other_sources`, `shared_benchmark`, `other_models` | 1,000 or 2,000; all; 300 to 2,000 | Section 6 and the appendix |

No development image is in `evaluation`, `evaluation_500` or `other_models`. `evaluation` and `evaluation_500` share some images.

## The main comparison

```bash
for m in edmc10 l6svhn dpceleba in64 fmnist; do
  python scripts/train_eye.py --model $m                                                        # the small eye, one to two and a half hours on one GPU
  python scripts/extract.py --model $m --split bank --eye --out $ARPEGGIO_ROOT/runs_eye          # the training images, also without their relations
  python scripts/extract.py --model $m --split evaluation --eye --out $ARPEGGIO_ROOT/runs_eye
  python scripts/score.py --model $m --split evaluation --out $ARPEGGIO_ROOT/runs_eye
  python prior_detectors/cfs.py --model $m --split evaluation
done
python scripts/evaluate.py --split evaluation --out $ARPEGGIO_ROOT/runs_eye --json small_eye.json
```

`small_eye.json` has AUROC, FPR95 and 95 % intervals of every pair, every data set and the mean of the five, for Arpeggio, its three terms (`far`, `way`, `unfamiliar`), p(x) itself (`-p`), the position alone and the width alone. The average is over the noise seeds 0, 1 and 2. The form of the method was fixed on the training images and the images of `development`; the images of `evaluation` were not used for it.

The same with the layers of the network itself before the stage, beside CFS. The other experiments start from these files:

```bash
for m in edmc10 l6svhn dpceleba in64 fmnist; do
  python scripts/extract.py --model $m --split bank
  python scripts/extract.py --model $m --split evaluation --measure    # --measure takes the relations from these images too: only for the comparison with measured widths
  python scripts/score.py --model $m --split evaluation
done
python scripts/evaluate.py --split evaluation --json main.json --also $ARPEGGIO_ROOT/runs/scores_cfs/evaluation=
```

With `--images 10000`, `cfs.py` keeps 10,000 training images in place of 50,000. CFS-kNN is slightly better so on ImageNet-64; `cfs_10000.json` has these values (`evaluate.py --split evaluation --models in64 --also $ARPEGGIO_ROOT/runs/scores_cfs/evaluation_10000= --json cfs_10000.json`).

`extract.py` compiles the blocks of the network (`torch.compile`), which takes a minute or two at its start and gives the same numbers up to rounding; `--plain` leaves it out.

## The other experiments

| script | content | results |
|---|---|---|
| `law.py` | unfamiliarity p of every set, from its spread along the axes, with the fit of lambda_k^p; also for the other generative models, on a scale that ends at JPEG images, with 10,000 training images, and with the small eye | `law.json`, `law_eye.json` |
| `relations.py`, `compose.py` | patches that change places, that come from one other image or from many; unfamiliar images whose patches change places (`--split evaluation --most 2000`) | `relations.json` |
| `relations_other.py` | both, for the other generative models | `relations.json` |
| `foretell.py` | the AUROC of p(x), told from the unfamiliarity p of the set alone (`--split evaluation`, or `--other`) | `relations.json` |
| `seams.py` | one half of an image from another one, familiar or not, with many seams, few or none; also while a network learns (`--network c000 --files init,snapshot_1M,...`) | `seams.json` |
| `relations_learning.py` | the relations while a network learns, with and without the arrangement | `relations_learning.json` |
| `chimera.py` | the eye of one model before the stage of another | `chimera.json` |
| `dose.py` | in-distribution images with a growing share of their patches in other places, with less contrast, and under each of the five ways to lose the relations | `dose.json` |
| `classes.py` | p(x) of the classes of CIFAR-100, similarity measured by DINOv2, digits of SVHN | `classes.json`, `similarity.json`, `digits.json` |
| `learning.py` | networks read while they learn, with and without the arrangement | `learning.json` |
| `image_statistics.py` | exchanged models; contrast, code length and other statistics | `image_statistics.json` |
| `shuffle_all.py` | all images with shuffled patches | `shuffle_all.json` |
| `strength.py` | strength of every block, for images without their relations and for other images | `strength.json` |
| `growth.py` | growth of the distance with the rank; relation of the three terms | `growth.json` |
| `width_from_position.py` | how well the width follows from the position of the image as it is; variance on the signal axes | `width_from_position.json` |
| `terms.py` | the three counts, alone and together; `--runs` with the small eye | `terms.json`, `terms_eye.json` |
| `rulers.py` | the same positions with other rulers | `rulers.json` |
| `breaks.py` | seventeen ways to make an image lose its relations | `breaks.json` |
| `choices.py` | every choice of the method, replaced one at a time; the terms with other weights | `choices.json` |
| `settings.py` | noise level, stage | `settings.json` |
| `train_images.py` | number of training images | `train_images.json` |
| `contamination.py` | out-of-distribution images among the training images that are kept | `contamination.json` |
| `kinds.py` | kind, source and storage as the noise grows | `kinds.json` |
| `storage.py` | all images of ImageNet-64 saved as the same JPEG first; the training images saved so, for `law.py --jpeg`; large photographs | `storage.json` |
| `noise.py` | 16 times the noise of the rule (images of other sources: `--seeds 0`) | `noise_x16.json` |
| `processed.py` | CIFAR-10-C, CIFAR-10.1, STL-10 | `processed.json` |
| `shared_benchmark.py` | one model for three in-distribution data sets (`--model edmc10 --seeds 0`, `--model dpceleba`) | `shared_benchmark.json` |
| `dinov2.py` | DINOv2 in the place of the generative model | `dinov2.json` |
| `time_per_image.py` | milliseconds per image, for several numbers of images at a time | `time_per_image.json` |
| `check_fast.py` | what `arpeggio/fast.py` reads against what `arpeggio/network.py` reads, block by block | |
| `../other_models/run.py`, `cfs.py`, `vae_bound.py` | other generative models | `other_models.json` |

Every script says at its top how it is called, what it needs and what it writes. The 20 pairs with sets that were not used while the method was made come from the main scripts with `--split unused_sets --models edmc10,l6svhn,dpceleba,in64` (`unused_sets.json`).

`python results/collect.py` gathers what the scripts have written under `$ARPEGGIO_ROOT/runs` into the files of `results/`. `python results/tables.py` prints the tables of the paper from them; `python results/tables.py main rulers` prints some of them. The values of the eight slower detectors, for every pair, are in `results/comparison_500.json`.

## Where the numbers come from

Everything about Arpeggio in `results/`, and CFS and CFS-kNN in `main.json`, `cfs_10000.json`, `unused_sets.json`, `storage.json`, `processed.json`, `contamination.json` and `noise_x16.json`, was written by the scripts of this folder.

Not from these scripts, but from those that they were rewritten from:

- CFS and CFS-kNN with the other generative models, and the likelihood bound of the VAEs, in `other_models.json`.
- The eight slower detectors in `comparison_500.json`. The scripts of `prior_detectors/slower/` were only run briefly in this form.
- The image arrays. `prep_64.py`, `prep_256.py` and `prep_latents.py` give the same images again (40 files of each set, latents of 24 images); the other scripts of `data_prep/` were not run in this form.

The training scripts were only run briefly in this form; the networks are those of the paper, trained with the scripts that they were rewritten from.
