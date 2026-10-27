"""Streamlit dashboard: live monitoring, personalised calibration, alerts and detection history.

    streamlit run app/dashboard.py
"""
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from drowsy import calibrate_runner, camera, config, fusion_data  # noqa: E402
from drowsy.alarm import Alarm  # noqa: E402
from drowsy.calibration import UserProfile, compute_profile, list_profiles  # noqa: E402
from drowsy.engine import DrowsinessEngine  # noqa: E402
from drowsy.history import History  # noqa: E402
from drowsy.monitor import ALERT, OK, WARNING, MonitorConfig  # noqa: E402

st.set_page_config(page_title="Driver Drowsiness Monitor", page_icon="🚗", layout="wide")
hist = History()
MODES = {"CNN + EAR (fusion)": "fusion", "CNN only": "cnn", "EAR only": "ear"}


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Settings")
    st.subheader("Source")
    source = st.radio("Video source", ["Webcam", "Video file"], horizontal=True)
    cam_idx = st.number_input("Camera index", 0, 8, 0) if source == "Webcam" else 0
    test_cam = st.button("📷 Test camera", width="stretch") if source == "Webcam" else False
    upload = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv"]) if source == "Video file" else None

    st.subheader("Detection")
    mode_label = st.selectbox("Method", list(MODES), help="Compare CNN-only, EAR-only and the fused decision.")
    mode = MODES[mode_label]
    low_light = st.toggle("Low-light enhancement", True, help="Gamma lift + CLAHE when the frame is dark.")
    ckpts = sorted(p.stem for p in config.MODELS_DIR.glob("*.pt") if p.stem != "baseline")   # baseline is evaluation-only
    ckpt = st.selectbox("CNN checkpoint", ckpts, index=ckpts.index("eyenet") if "eyenet" in ckpts else 0) if ckpts else None
    w_cnn = st.slider("CNN weight in fusion", 0.0, 1.0, 0.5, 0.05) if mode == "fusion" else 0.5

    st.subheader("Personalised profile")
    profiles = ["default"] + [p for p in list_profiles() if p != "default"]
    prof_name = st.selectbox("Profile", profiles)
    try:
        profile = UserProfile.load(prof_name)
    except FileNotFoundError:
        profile = UserProfile()
    profile.ear_threshold = st.slider("Eye-closure EAR threshold", 0.10, 0.40, float(profile.ear_threshold), 0.005,
                                      help="Below this EAR the eye counts as closed. Calibration sets it from your own eyes.")
    profile.mar_threshold = st.slider("Yawn MAR threshold", 0.30, 1.20, float(profile.mar_threshold), 0.01)
    new_name = st.text_input("New profile name", "me")
    calibrate_clicked = st.button("🎯 Calibrate (12 s)", width="stretch",
                                  help="8 s eyes open, then 4 s eyes closed. Uses the selected webcam.")

    st.subheader("Alerts")
    micro = st.slider("Micro-sleep: eyes closed for (s)", 0.5, 3.0, 1.2, 0.1)
    perclos_alert = st.slider("PERCLOS alert level", 0.15, 0.60, 0.30, 0.05)
    sound = st.toggle("Sound alarm", True)

    st.divider()
    running = st.toggle("🟢 Start monitoring", False, key="running")


tab_live, tab_rec, tab_hist, tab_res, tab_about = st.tabs(
    ["Live monitor", "Record eval data", "History", "Model results", "About"])


# ----------------------------------------------------------------- static tabs
def render_history():
    sessions = hist.sessions()
    if sessions.empty:
        st.info("No sessions yet. Start monitoring to record one.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Sessions", len(sessions))
    c2.metric("Alerts (all time)", int(sessions["alerts"].sum()))
    c3.metric("Yawns (all time)", int(sessions["yawns"].sum()))
    st.dataframe(sessions, width="stretch", hide_index=True)
    sid = st.selectbox("Inspect session", sessions["id"].tolist())
    s = hist.samples(sid)
    if not s.empty:
        s["seconds"] = s["t"] - s["t"].iloc[0]
        st.caption("Fatigue score and PERCLOS over the session")
        st.line_chart(s.set_index("seconds")[["fatigue", "perclos"]])
        st.caption("EAR and P(closed)")
        st.line_chart(s.set_index("seconds")[["ear", "p_closed"]])
    ev = hist.events(sid)
    st.caption("Events")
    if ev.empty:
        st.write("No events in this session.")
    else:
        st.dataframe(ev[["time", "type", "value", "detail"]], width="stretch", hide_index=True)


def render_results():
    res = config.RESULTS_DIR
    if not (res / "tables.md").exists():
        st.info("Run `python scripts/evaluate.py` to generate evaluation results.")
        return
    st.markdown((res / "tables.md").read_text())
    for fig in ("roc", "confusion", "lowlight", "training_curves", "per_condition", "fusion"):
        p = res / "figures" / f"{fig}.png"
        if p.exists():
            st.image(str(p), width="stretch")
    if (res / "fusion_tables.md").exists():
        st.markdown((res / "fusion_tables.md").read_text())


with tab_hist:
    render_history()
with tab_res:
    render_results()
with tab_about:
    st.markdown("""
**Pipeline:** webcam → (low-light enhancement) → MediaPipe Face Mesh → EAR / MAR + eye-crop CNN →
fusion → time-based monitor (PERCLOS, micro-sleeps, blinks, yawns) → alerts + SQLite history.

**Personalisation:** *Calibrate* measures your open/closed EAR and resting mouth ratio and stores a profile
in `profiles/`, so the thresholds fit your eyes instead of a global constant.

*Educational prototype — not a certified safety device.*
""")


# ----------------------------------------------------------------- live tab
def frame_source():
    if source == "Video file":
        if upload is None:
            st.warning("Upload a video in the sidebar.")
            return None, None
        tmp = Path(tempfile.gettempdir()) / f"drowsy_{upload.name}"
        tmp.write_bytes(upload.getbuffer())
        cap = cv2.VideoCapture(str(tmp))
        if not cap.isOpened():
            st.error("Cannot decode that video file.")
            return None, None
        return cap, upload.name
    cap, err = camera.open_camera(int(cam_idx))
    if cap is None:
        st.error(err)
        return None, None
    return cap, f"camera{int(cam_idx)}"


def make_engine():
    return DrowsinessEngine(
        profile, mode, config.MODELS_DIR / f"{ckpt}.pt" if ckpt else config.MODELS_DIR / "eyenet.pt",
        low_light=low_light, w_cnn=w_cnn,
        monitor_cfg=MonitorConfig(microsleep_s=micro, perclos_alert=perclos_alert))


def run_calibration(slot, cap):
    def frames():
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f

    msg = st.empty()
    bar = st.progress(0.0)
    eng = DrowsinessEngine(profile, "ear", draw=False)

    def cb(text):
        def f(frame, el, total):
            msg.info(text)
            bar.progress(min(el / total, 1.0))
            slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
        return f

    try:
        o_ears, o_mars = calibrate_runner.collect_features(eng._mesh, frames(), 8.0, on_frame=cb("👀 Look at the camera, eyes OPEN"))
        time.sleep(0.5)
        c_ears, _ = calibrate_runner.collect_features(eng._mesh, frames(), 4.0, on_frame=cb("😑 Now CLOSE your eyes (gently)"))
        if len(o_ears) < 10:
            raise RuntimeError("Face not detected for enough frames. Improve lighting and face the camera.")
        prof = compute_profile(new_name, o_ears, o_mars, c_ears if len(c_ears) > 5 else None)
        prof.save()
        msg.success(f"Saved profile '{new_name}': EAR open {prof.ear_open:.3f} → threshold {prof.ear_threshold:.3f}; "
                    f"yawn MAR {prof.mar_threshold:.2f}. Select it in the sidebar.")
    except Exception as e:  # noqa: BLE001 - shown to the user
        msg.error(str(e))
    finally:
        eng.close()
        bar.empty()


with tab_rec:
    st.markdown(
        "Records the ground-truthed protocol used to compare **CNN-only vs EAR-only vs CNN + EAR**. "
        "Follow the on-screen instruction: **15 s eyes open (blink naturally) → 8 s eyes closed**, repeated. "
        "Only numbers (EAR, CNN probability, brightness, label) are saved, never video frames.")
    c1, c2, c3 = st.columns(3)
    rec_subject = c1.text_input("Subject", "me", help="Use a different subject per setup, e.g. me_glasses / me_noglasses.")
    rec_cond = c2.selectbox("Lighting condition", ["normal", "dim"], help="Dim the room lights for 'dim'.")
    rec_rounds = c3.number_input("Rounds", 1, 4, 2)
    st.caption(f"Duration ≈ {fusion_data.total_seconds(int(rec_rounds)):.0f} s. Source must be Webcam.")
    rec_clicked = st.button("⏺ Start recording", type="primary", disabled=source != "Webcam")
    rec_video, rec_status = st.empty(), st.empty()
    existing = sorted((config.RESULTS_DIR / "fusion_data").glob("*.csv")) if (config.RESULTS_DIR / "fusion_data").exists() else []
    if existing:
        st.write("Recorded so far:", ", ".join(p.stem for p in existing))
        st.code("python scripts/eval_fusion.py && python scripts/update_report.py", language="bash")


with tab_live:
    banner = st.empty()
    video_col, stat_col = st.columns([3, 2])
    video = video_col.empty()
    with stat_col:
        r1 = st.columns(2)
        r2 = st.columns(2)
        r3 = st.columns(2)
        m_state, m_eyes = r1[0].empty(), r1[1].empty()
        m_ear, m_mar = r2[0].empty(), r2[1].empty()
        m_perclos, m_yawn = r3[0].empty(), r3[1].empty()
        chart = st.empty()
        events_box = st.empty()
    foot = st.empty()

    if rec_clicked:
        cap, _ = frame_source()
        if cap is not None:
            eng = DrowsinessEngine(UserProfile(), "fusion", config.MODELS_DIR / f"{ckpt or 'eyenet'}.pt",
                                   low_light=low_light, draw=False)

            def show(frame, text, remaining, recording):
                rec_video.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
                (rec_status.error if recording else rec_status.info)(
                    f"{'🔴 RECORDING: ' if recording else ''}{text} ({max(remaining, 0):.0f} s)")
            try:
                rows = fusion_data.run_protocol(eng, cap, rec_subject.strip() or "me", rec_cond, int(rec_rounds), on_frame=show)
                if rows:
                    out = fusion_data.save_rows(rows, rec_subject.strip() or "me", rec_cond)
                    rec_status.success(f"Saved {out.name}: {fusion_data.summarize(rows)}")
                else:
                    rec_status.error("No face detected during recording. Improve lighting / framing and retry.")
            finally:
                cap.release()
                eng.close()
        video.info("Recording was shown in the 'Record eval data' tab.")
    elif test_cam:
        cap, _ = frame_source()
        if cap is not None:
            eng = DrowsinessEngine(UserProfile(), "ear", draw=True, low_light=low_light)
            t_start = time.time()
            t_end, got = t_start + 10.0, False
            try:
                while time.time() < t_end:     # 10 s live preview, not a single snapshot
                    ok, frame = cap.read()
                    if not ok:
                        break
                    r = eng.process(frame, time.time() - t_start)   # real time, so yawns/closures are timed
                    got = True
                    video.image(cv2.cvtColor(r.frame, cv2.COLOR_BGR2RGB), width="stretch")
                    (banner.success if r.face and r.status.state == OK else banner.warning)(
                        ("⚠️ " + "; ".join(r.status.reasons) + " · " if r.status.reasons else "")
                        + f"Camera OK ({frame.shape[1]}×{frame.shape[0]}), brightness {r.brightness:.0f}/255"
                        + (f", face found (EAR {r.ear:.2f}, MAR {r.mar:.2f})" if r.face
                           else ", but no face detected. Face the camera / add light.")
                        + " · 10 s preview only: switch on **Start monitoring** for continuous live detection.")
                if not got:
                    banner.error("Camera opened but no frame was returned.")
            finally:
                cap.release()
                eng.close()
    elif calibrate_clicked:
        cap, _ = frame_source() if source == "Webcam" else (None, None)
        if source != "Webcam":
            st.warning("Calibration uses the webcam; switch the source to Webcam.")
        elif cap is not None:
            run_calibration(video, cap)
            cap.release()
    elif not running:
        video.info("Press the **🟢 Start monitoring** toggle at the bottom of the sidebar for continuous live detection. "
                   "(**Test camera** only shows a 10-second preview.) Calibrate first for personalised thresholds.")
        banner.info("Idle")
    else:
        cap, src_name = frame_source()
        if cap is not None:
            engine = make_engine()
            alarm = Alarm(sound)
            sid = hist.start_session(profile.name, mode, src_name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            use_video_clock = source == "Video file" and fps > 0
            series = deque(maxlen=240)
            recent_events = deque(maxlen=8)
            last_log, last_chart, last_state, n, t0 = 0.0, 0.0, OK, 0, time.time()
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t = n / fps if use_video_clock else time.time() - t0
                    n += 1
                    r = engine.process(frame, t)
                    s = r.status
                    for ev in s.events:
                        hist.log_event(sid, time.time(), ev["type"], ev["value"])
                        recent_events.appendleft(f"{time.strftime('%H:%M:%S')} · {ev['type']} ({ev['value']:.1f}s)")
                    if s.state == ALERT:
                        if last_state != ALERT:
                            hist.log_event(sid, time.time(), "alert", s.fatigue_score, "; ".join(s.reasons))
                            recent_events.appendleft(f"{time.strftime('%H:%M:%S')} · ALERT {'; '.join(s.reasons)}")
                        alarm.trigger()
                    last_state = s.state

                    video.image(cv2.cvtColor(r.frame, cv2.COLOR_BGR2RGB), width="stretch")
                    if s.state == ALERT:
                        banner.error(f"🚨 DROWSY — {'; '.join(s.reasons) or 'take a break'}")
                    elif s.state == WARNING:
                        banner.warning(f"⚠️ Fatigue warning — {'; '.join(s.reasons)}")
                    else:
                        banner.success("✅ Driver alert")
                    m_state.metric("Fatigue score", f"{s.fatigue_score:.0f}/100")
                    m_eyes.metric("Eyes", ("closed" if s.eyes_closed else "open") if r.face else "no face",
                                  f"{s.closure_s:.1f}s closed" if s.eyes_closed else None, delta_color="inverse")
                    m_ear.metric("EAR (thr %.2f)" % profile.ear_threshold, f"{r.ear:.3f}" if r.ear is not None else "–")
                    m_mar.metric("MAR (thr %.2f)" % profile.mar_threshold, f"{r.mar:.2f}" if r.mar is not None else "–")
                    m_perclos.metric("PERCLOS 30 s", f"{s.perclos:.0%}")
                    m_yawn.metric("Yawns / blinks/min", f"{s.yawns_recent} / {s.blinks_per_min:.0f}")
                    if t - last_chart >= 0.5:
                        last_chart = t
                        series.append({"fatigue": s.fatigue_score, "P(closed)": (r.p_closed or 0) * 100,
                                       "EAR×100": (r.ear or 0) * 100})
                        chart.line_chart(pd.DataFrame(series), height=220)
                        events_box.markdown("**Recent events**  \n" + ("  \n".join(recent_events) or "none"))
                    foot.caption(f"{r.latency_ms:.0f} ms/frame · brightness {r.brightness:.0f}"
                                 f"{' · low-light mode' if r.enhanced else ''} · {mode_label}")
                    if t - last_log >= 1.0:
                        last_log = t
                        hist.log_sample(sid, time.time(), r.ear, r.mar, r.p_closed, s.perclos,
                                        s.fatigue_score, s.state, r.brightness)
            finally:
                hist.end_session(sid)
                cap.release()
                engine.close()
