import csv
from types import SimpleNamespace

import numpy as np

from drowsy import fusion_data


class FakeCap:
    def read(self):
        return True, np.zeros((8, 8, 3), np.uint8)


class FakeEngine:
    """Reports 'closed' evidence whenever the protocol is in a closed segment (via the shared clock)."""
    def __init__(self, clock):
        self.clock = clock

    def process(self, frame, t):
        return SimpleNamespace(face=True, p_cnn=0.1, ear=0.3, brightness=100.0, enhanced=False)


def test_protocol_labels_and_lead_in_not_recorded(monkeypatch):
    monkeypatch.setattr(fusion_data, "schedule", lambda rounds=1, **k: [("OPEN", 0.3, 0), ("CLOSE", 0.2, 1)])
    shown = []
    rows = fusion_data.run_protocol(FakeEngine(None), FakeCap(), "s", "normal", rounds=1, lead_in=0.1,
                                    on_frame=lambda f, t, r, rec: shown.append(rec))
    assert {r["closed"] for r in rows} == {0, 1}
    assert False in shown and True in shown          # lead-in frames are displayed but not recorded
    assert len(rows) == sum(shown)


def test_save_rows_roundtrip(tmp_path):
    rows = [dict(subject="s", condition="dim", closed=1, ear=0.1, p_cnn=0.9, brightness=40.0, enhanced=1)]
    out = fusion_data.save_rows(rows, "s", "dim", tmp_path)
    assert out.name == "s_dim.csv"
    assert list(csv.DictReader(open(out)))[0]["closed"] == "1"
    assert "1 frames" in fusion_data.summarize(rows)


def test_open_camera_failure_returns_message(monkeypatch):
    import cv2
    from drowsy import camera
    class Dead:
        def __init__(self, *a): pass
        def isOpened(self): return False
        def release(self): pass
    monkeypatch.setattr(cv2, "VideoCapture", Dead)
    cap, err = camera.open_camera(0)
    assert cap is None and "Camera" in err
