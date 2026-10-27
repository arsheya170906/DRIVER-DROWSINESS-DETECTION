import numpy as np

from drowsy import fusion
from drowsy.calibration import UserProfile, compute_profile, robust_open_level


def test_personalised_threshold_scales_with_user():
    rng = np.random.RandomState(0)
    wide = compute_profile("wide", rng.normal(0.38, 0.01, 200), rng.normal(0.15, 0.01, 200))
    narrow = compute_profile("narrow", rng.normal(0.24, 0.01, 200), rng.normal(0.15, 0.01, 200))
    assert wide.ear_threshold > narrow.ear_threshold
    assert 0.70 * 0.38 < wide.ear_threshold < 0.80 * 0.38


def test_blinks_do_not_pull_open_level_down():
    ears = np.concatenate([np.full(180, 0.30), np.full(20, 0.05)])
    assert abs(robust_open_level(ears) - 0.30) < 1e-6


def test_closed_phase_sets_midpoint_style_threshold():
    p = compute_profile("x", np.full(50, 0.30), np.full(50, 0.15), closed_ears=np.full(20, 0.10))
    assert np.isclose(p.ear_threshold, 0.10 + 0.4 * 0.20)
    assert p.ear_closed == 0.10


def test_profile_roundtrip(tmp_path):
    p = UserProfile(name="t", ear_threshold=0.2, calibrated=True)
    p.save(tmp_path)
    assert UserProfile.load("t", tmp_path).ear_threshold == 0.2


def test_ear_prob_monotonic_and_centred():
    assert fusion.ear_closed_prob(0.10, 0.22) > 0.5 > fusion.ear_closed_prob(0.32, 0.22)
    assert abs(fusion.ear_closed_prob(0.22, 0.22) - 0.5) < 1e-9


def test_fuse_modes_and_fallbacks():
    assert fusion.fuse(0.8, 0.2, "cnn") == 0.8
    assert fusion.fuse(0.8, 0.2, "ear") == 0.2
    assert abs(fusion.fuse(0.8, 0.2, "fusion") - 0.5) < 1e-9
    assert fusion.fuse(None, 0.2, "fusion") == 0.2
    assert fusion.fuse(0.8, None, "fusion") == 0.8
