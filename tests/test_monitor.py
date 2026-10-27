from drowsy.monitor import ALERT, OK, WARNING, DrowsinessMonitor


def run(mon, seconds, closed, mouth=False, fps=20, t0=0.0):
    st = None
    for i in range(int(seconds * fps)):
        st = mon.update(t0 + i / fps, 0.9 if closed else 0.05, mouth)
    return st, t0 + seconds


def test_normal_blinks_do_not_alert():
    m = DrowsinessMonitor()
    t = 0.0
    for _ in range(10):
        _, t = run(m, 2.0, False, t0=t)
        st, t = run(m, 0.2, True, t0=t)
    st, _ = run(m, 1.0, False, t0=t)
    assert st.state == OK
    assert m.n_blinks >= 8 and m.n_microsleeps == 0


def test_microsleep_triggers_alert_once():
    m = DrowsinessMonitor()
    _, t = run(m, 3.0, False)
    st, t = run(m, 2.0, True, t0=t)
    assert st.state == ALERT and st.closure_s >= 1.2
    assert m.n_microsleeps == 1


def test_alert_clears_after_eyes_open_and_window_decays():
    m = DrowsinessMonitor()
    _, t = run(m, 2.0, True)
    st, t = run(m, 40.0, False, t0=t)
    assert st.state == OK


def test_yawn_needs_sustained_mouth_opening():
    m = DrowsinessMonitor()
    run(m, 0.5, False, mouth=True)
    assert m.n_yawns == 0
    m = DrowsinessMonitor()
    st, _ = run(m, 2.0, False, mouth=True)
    assert m.n_yawns == 1 and st.state == WARNING


def test_no_face_eventually_warns():
    m = DrowsinessMonitor()
    st = None
    for i in range(100):
        st = m.update(i / 20, None, False, face_present=False)
    assert not st.face_present and st.state == WARNING


def test_frame_rate_independence():
    a, b = DrowsinessMonitor(), DrowsinessMonitor()
    sa, _ = run(a, 2.0, True, fps=10)
    sb, _ = run(b, 2.0, True, fps=30)
    assert sa.state == sb.state == ALERT
