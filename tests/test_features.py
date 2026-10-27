import numpy as np

from drowsy import features


def _pts_with_eye(open_h):
    pts = np.zeros((478, 2))
    # right eye: p1..p6 laid out as a rectangle-ish eye of width 30, height open_h
    p = {33: (0, 0), 160: (10, -open_h / 2), 158: (20, -open_h / 2), 133: (30, 0),
         153: (20, open_h / 2), 144: (10, open_h / 2)}
    for k, v in p.items():
        pts[k] = v
    return pts


def test_ear_open_greater_than_closed():
    open_ear = features.ear(_pts_with_eye(12), features.RIGHT_EYE_EAR)
    closed_ear = features.ear(_pts_with_eye(1), features.RIGHT_EYE_EAR)
    assert np.isclose(open_ear, 12 / 30)
    assert closed_ear < open_ear / 5


def test_ear_degenerate_is_zero():
    assert features.ear(np.zeros((478, 2)), features.RIGHT_EYE_EAR) == 0.0


def test_mar_grows_with_mouth_opening():
    def mouth(opening):
        pts = np.zeros((478, 2))
        pts[78], pts[308] = (0, 0), (40, 0)
        for (u, l), x in zip(features.MOUTH_PAIRS, (10, 20, 30)):
            pts[u], pts[l] = (x, -opening / 2), (x, opening / 2)
        return pts
    assert features.mar(mouth(2)) < 0.1 < features.mar(mouth(30))


def test_eye_box_inside_frame():
    pts = np.random.RandomState(0).rand(478, 2) * 100
    x0, y0, x1, y1 = features.eye_box(pts, features.LEFT_EYE_CONTOUR, (90, 80, 3))
    assert 0 <= x0 < x1 <= 80 and 0 <= y0 < y1 <= 90
