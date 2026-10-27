import numpy as np
import torch

from drowsy import augment, data, lowlight
from drowsy import model as M


def test_parse_name():
    m = data.parse_name("s0036_00513_1_0_0_2_1_03.png")
    assert m == dict(subject=36, gender=1, glasses=0, label=0, reflections=2, lighting=1, sensor=3)


def test_split_is_subject_disjoint_and_complete():
    subjects = np.repeat(np.arange(1, 38), 5)
    sp = data.make_splits(subjects)
    sets = [set(v) for v in sp.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert set().union(*sets) == set(range(1, 38))


def test_models_output_two_classes():
    x = torch.rand(4, 1, 64, 64)
    for arch in M.ARCHS:
        assert M.build(arch).eval()(x).shape == (4, 2)
    assert M.n_params(M.build("eyenet")) < 300_000


def test_augment_keeps_range_and_shape():
    x = torch.rand(8, 1, 64, 64)
    y = augment.train_augment(x)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_darken_reduces_brightness_and_enhance_restores_it():
    img = (np.random.RandomState(0).rand(64, 64) * 200 + 30).astype(np.uint8)
    dark = lowlight.darken_np(img, 0.8)
    assert dark.mean() < 0.5 * img.mean()
    assert lowlight.enhance_gray(dark).mean() > 1.5 * dark.mean()
    assert lowlight.is_low_light(np.repeat(dark[..., None], 3, 2))
