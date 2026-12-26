"""Arpeggio: out-of-distribution detection with a frozen generative model.

models.py    the networks, as D(y, sigma)
network.py   one pass of a network: the position v(x) of an image and the strengths z(x) of the blocks, also of the training images without their relations
eye.py       the small eye, in the place of everything before the 8 x 8 stage
waves.py, fast.py   the same network and score, written for speed
score.py     the signal axes, the unfamiliarity p(x), the distance to the training images, the score, AUROC and FPR95
data.py      configurations, image arrays, image lists
"""
