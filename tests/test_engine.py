import numpy as np
import pytest

from drowsy import model as M
from drowsy.engine import DrowsinessEngine


@pytest.fixture
def ckpt(tmp_path):
    p = tmp_path / "m.pt"
    M.save_checkpoint(M.build("eyenet"), "eyenet", p)
    return p


def test_engine_handles_frame_without_face(ckpt):
    eng = DrowsinessEngine(mode="fusion", checkpoint=ckpt)
    frame = np.zeros((240, 320, 3), np.uint8)
    r = eng.process(frame, 0.0)
    assert not r.face and r.p_closed is None and r.frame.shape == frame.shape
    eng.close()


def test_engine_low_light_flag(ckpt):
    eng = DrowsinessEngine(mode="ear")
    assert eng.process(np.full((120, 160, 3), 10, np.uint8), 0.0).enhanced
    assert not eng.process(np.full((120, 160, 3), 200, np.uint8), 1.0).enhanced
    eng.close()
