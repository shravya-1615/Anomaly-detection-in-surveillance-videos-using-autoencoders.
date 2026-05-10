import os
import time
import threading
import cv2
import numpy as np
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from collections import deque
from datetime import datetime

from config_convlstm import PROJECT_ROOT, MODELS_DIR, FRAME_SIZE, GRAYSCALE, SEQ_LEN
from utils_convlstm import mse_seq_error
from moviepy.editor import VideoFileClip, AudioFileClip

# ------------------- SETTINGS -------------------
WEBCAM_INDEX = 0
WINDOW_NAME = "Webcam Anomaly Detection (Q to quit)"

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, f"webcam_output_v3_{run_id}.mp4")

TARGET_FPS = 25
INFER_EVERY_N_FRAMES = 3

CALIB_SECONDS = 5.0              # increased for more stable baseline
MIN_BASELINE_READY = 30

K_MAD_RECON = 4.5
K_MAD_FLOW = 3.5
MOTION_AREA_K_MAD = 4.0

SMOOTH_WINDOW = 9
BASELINE_WINDOW = 300

MIN_ANOMALY_FRAMES = 4
MIN_NORMAL_FRAMES = 6

MOTION_AREA_MIN_PIXELS_FRAC = 0.01
MOTION_SPIKE_MULTIPLIER = 1.9

ALARM_FREQ = 1300
ALARM_DUR_MS = 250
ALARM_GAP_SEC = 0.02

MOTION_DOWNSCALE_W = 320
MOTION_DOWNSCALE_H = 180
# ----------------------------------------------


def preprocess_frame(frame_bgr):
    f = cv2.resize(frame_bgr, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
    if GRAYSCALE:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = g[:, :, None]
        return g.astype(np.float32) / 255.0
    rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def mad_threshold(values, k):
    v = np.asarray(values, dtype=np.float32)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) + 1e-9
    return med + k * mad, med, mad


def _small_gray(frame_bgr):
    small = cv2.resize(
        frame_bgr,
        (MOTION_DOWNSCALE_W, MOTION_DOWNSCALE_H),
        interpolation=cv2.INTER_AREA
    )
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def optical_flow_score(prev_bgr, curr_bgr):
    prev_g = _small_gray(prev_bgr)
    curr_g = _small_gray(curr_bgr)

    flow = cv2.calcOpticalFlowFarneback(
        prev_g, curr_g, None,
        pyr_scale=0.5, levels=2, winsize=15,
        iterations=2, poly_n=5, poly_sigma=1.2, flags=0
    )
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(np.mean(np.tanh(mag / 5.0)))


def motion_area_fraction(prev_bgr, curr_bgr):
    prev_g = _small_gray(prev_bgr)
    curr_g = _small_gray(curr_bgr)

    diff = cv2.absdiff(prev_g, curr_g)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, th = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    moving = np.count_nonzero(th)
    total = th.size
    return float(moving) / float(total + 1e-9)


# ---------------- Alarm thread ----------------
alarm_active = False
alarm_thread_started = False
alarm_lock = threading.Lock()

def alarm_loop():
    try:
        import winsound
    except Exception:
        return

    while True:
        with alarm_lock:
            active = alarm_active
        if active:
            winsound.Beep(ALARM_FREQ, ALARM_DUR_MS)
            time.sleep(ALARM_GAP_SEC)
        else:
            time.sleep(0.1)

def set_alarm(on: bool):
    global alarm_active, alarm_thread_started
    with alarm_lock:
        alarm_active = on
    
    if not alarm_thread_started:
        t = threading.Thread(target=alarm_loop, daemon=True)
        t.start()
        alarm_thread_started = True
# ----------------------------------------------
def save_precision_recall_graph(scores, preds, output_dir):

    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    if len(scores) == 0:
        return

    precision, recall, _ = precision_recall_curve(preds, scores)

    plt.figure(figsize=(6,5))
    plt.plot(recall, precision, color="cyan", linewidth=2, label="Proposed Model")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()

    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    path = os.path.join(graphs_dir, "precision_recall_curve.png")
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Precision-Recall graph saved: {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model_path = os.path.join(MODELS_DIR, "convlstm_autoencoder.keras")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    print("✅ Loading model...")
    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={"Orthogonal": keras.initializers.Orthogonal}
    )

    model_seq_len = model.input_shape[1]
    if model_seq_len is None:
        model_seq_len = SEQ_LEN
    model_seq_len = int(model_seq_len)

    print(f"✅ Using model sequence length: {model_seq_len}")

    # Use DirectShow on Windows for smoother webcam capture
    cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(WEBCAM_INDEX)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {WEBCAM_INDEX} (try 1).")

    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        TARGET_FPS,
        (w, h)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("VideoWriter failed (try MJPG codec).")

    seq_buf = []
    smooth_recon = deque(maxlen=SMOOTH_WINDOW)
    smooth_flow = deque(maxlen=SMOOTH_WINDOW)

    # calibration buffers
    calib_recon = []
    calib_flow = []
    calib_area = []

    prev_frame = None
    state = "CALIBRATING"
    anom_cnt = 0
    norm_cnt = 0

    start_time = time.time()
    next_frame_time = time.perf_counter()
    frame_period = 1.0 / float(TARGET_FPS)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    frame_id = 0
    # For precision-recall graph
    all_scores = []
    all_preds = []
    print("✅ Started webcam detection. Press Q to quit.")

    # fixed thresholds after calibration
    threshold_ready = False
    thr_flow = None
    thr_recon = None
    thr_area = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if prev_frame is None:
            prev_frame = frame.copy()

        flow_s = optical_flow_score(prev_frame, frame)
        smooth_flow.append(flow_s)
        flow_sm = float(np.mean(smooth_flow))

        area_frac = motion_area_fraction(prev_frame, frame)

        x = preprocess_frame(frame)
        seq_buf.append(x)
        if len(seq_buf) > model_seq_len:
            seq_buf.pop(0)

        do_infer = (frame_id % INFER_EVERY_N_FRAMES == 0)

        recon_sm = None
        if len(seq_buf) == model_seq_len and do_infer:
            seq = np.expand_dims(np.array(seq_buf, dtype=np.float32), axis=0)
            recon = model.predict(seq, verbose=0)
            recon_mse = float(mse_seq_error(seq, recon)[0])
            smooth_recon.append(recon_mse)
            recon_sm = float(np.mean(smooth_recon))

        elapsed = time.time() - start_time

        # ---------------- CALIBRATION ----------------
        if not threshold_ready:
            if recon_sm is not None:
                calib_recon.append(recon_sm)
            calib_flow.append(flow_sm)
            calib_area.append(area_frac)

            state = "CALIBRATING"
            set_alarm(False)

            enough_time = elapsed >= CALIB_SECONDS
            enough_data = (
                len(calib_flow) >= MIN_BASELINE_READY and
                len(calib_area) >= MIN_BASELINE_READY and
                len(calib_recon) >= max(10, model_seq_len)
            )

            if enough_time and enough_data:
                thr_flow, _, _ = mad_threshold(calib_flow, K_MAD_FLOW)
                thr_recon, _, _ = mad_threshold(calib_recon, K_MAD_RECON)
                thr_area, _, _ = mad_threshold(calib_area, MOTION_AREA_K_MAD)

                threshold_ready = True
                state = "NORMAL"

                print("✅ Calibration complete")
                print(f"   ThrFlow  = {thr_flow:.4f}")
                print(f"   ThrRecon = {thr_recon:.6f}")
                print(f"   ThrArea  = {thr_area:.6f}")

        # ---------------- DETECTION ----------------
        else:
            flow_anom = (flow_sm > thr_flow)
            area_anom = (area_frac > max(thr_area, MOTION_AREA_MIN_PIXELS_FRAC))
            flow_spike = (flow_sm > thr_flow * MOTION_SPIKE_MULTIPLIER and area_anom)

            recon_anom = False
            if recon_sm is not None:
                recon_anom = (recon_sm > thr_recon)

            # fixed stable decision
            is_anom = ((flow_anom and area_anom and recon_anom) or flow_spike)
            score = recon_sm if recon_sm is not None else flow_sm
            all_scores.append(score)
            all_preds.append(1 if is_anom else 0)
            if is_anom:
                anom_cnt += 1
                norm_cnt = 0
            else:
                norm_cnt += 1
                anom_cnt = 0

            if state != "ANOMALY" and anom_cnt >= MIN_ANOMALY_FRAMES:
                state = "ANOMALY"
            elif state == "ANOMALY" and norm_cnt >= MIN_NORMAL_FRAMES:
                state = "NORMAL"
            elif state != "ANOMALY":
                state = "NORMAL"

            set_alarm(state == "ANOMALY")

        prev_frame = frame.copy()

        # ---------------- OVERLAY ----------------
        display = frame.copy()
        cv2.putText(display, f"Status: {state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95,
                    (0, 0, 255) if state == "ANOMALY" else (0, 255, 0), 2)

        cv2.putText(display, f"Flow:{flow_sm:.3f} Area:{area_frac*100:.1f}%", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        if recon_sm is not None:
            cv2.putText(display, f"Recon:{recon_sm:.4f}", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        if threshold_ready:
            cv2.putText(display,
                        f"ThrFlow:{thr_flow:.3f} ThrArea:{thr_area*100:.1f}% ThrRecon:{thr_recon:.4f}",
                        (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

        if state == "ANOMALY":
            cv2.rectangle(display, (5, 5), (w - 5, h - 5), (0, 0, 255), 8)

        cv2.imshow(WINDOW_NAME, display)
        writer.write(display)

        next_frame_time += frame_period
        sleep_time = next_frame_time - time.perf_counter()
        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            next_frame_time = time.perf_counter()

        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    set_alarm(False)
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    save_precision_recall_graph(all_scores, all_preds, OUTPUT_DIR)
    print(f"✅ Saved output: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()  