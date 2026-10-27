import numpy as np

from drowsy import lowlight


def _img():
    return (np.random.RandomState(0).rand(64, 64) * 200 + 30).astype(np.uint8)


def test_alt_degradations_are_darker_and_valid():
    img = _img()
    for kind in ("shot", "side"):
        out = lowlight.degrade_alt(img, 0.8, kind)
        assert out.dtype == np.uint8 and out.shape == img.shape
        assert out.mean() < 0.7 * img.mean()


def test_alt_level_zero_keeps_most_content():
    img = _img()
    assert abs(float(lowlight.degrade_alt(img, 0.0, "side").mean()) - float(img.mean())) < 3


def test_alt_unknown_kind_raises():
    import pytest
    with pytest.raises(ValueError):
        lowlight.degrade_alt(_img(), 0.5, "fog")
