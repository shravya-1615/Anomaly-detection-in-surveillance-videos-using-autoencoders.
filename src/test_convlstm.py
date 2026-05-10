import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from config_convlstm import (
    DATA_OUT_DIR, MODELS_DIR, GRAPHS_DIR, ANOMALY_FRAMES_DIR,
    THRESHOLD_K, BATCH_SIZE, GRAYSCALE
)
from utils_convlstm import ensure_dir, load_npy, mse_seq_error, save_frame_rgb01


def main():
    ensure_dir(GRAPHS_DIR)
    ensure_dir(ANOMALY_FRAMES_DIR)

    model_path = os.path.join(MODELS_DIR, "convlstm_autoencoder.keras")
    test_path = os.path.join(DATA_OUT_DIR, "X_test_seq.npy")
    last_path = os.path.join(DATA_OUT_DIR, "X_test_last_frames.npy")
    train_err_path = os.path.join(MODELS_DIR, "convlstm_train_errors.npy")

    if not os.path.isfile(model_path):
        raise FileNotFoundError("Model not found. Run: python src\\train_convlstm.py")
    if not os.path.isfile(test_path) or not os.path.isfile(last_path):
        raise FileNotFoundError("Test sequences not found. Run: python src\\prepare_sequences.py")
    if not os.path.isfile(train_err_path):
        raise FileNotFoundError("Train errors not found. Run: python src\\train_convlstm.py")

    print("✅ Loading model...")
    model = tf.keras.models.load_model(model_path)

    print("✅ Loading test sequences...")
    X_test = load_npy(test_path)
    last_frames = load_npy(last_path)
    print(f"X_test: {X_test.shape}, last_frames: {last_frames.shape}")

    train_errors = load_npy(train_err_path)
    mu, sigma = float(np.mean(train_errors)), float(np.std(train_errors))
    threshold = mu + THRESHOLD_K * sigma

    print(f"\nThreshold = mean(train_err) + {THRESHOLD_K}*std(train_err)")
    print(f"mean={mu:.6f}, std={sigma:.6f}, threshold={threshold:.6f}")

    print("✅ Reconstructing test sequences...")
    X_hat = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
    test_errors = mse_seq_error(X_test, X_hat)
    anomalies = test_errors > threshold

    print(f"\nTotal test sequences: {len(X_test)}")
    print(f"Detected anomalous sequences: {int(np.sum(anomalies))}")

    # Error graph
    plt.figure()
    plt.plot(test_errors, label="seq_reconstruction_error")
    plt.axhline(threshold, linestyle="--", label="threshold")
    plt.xlabel("Sequence Index")
    plt.ylabel("MSE Error")
    plt.title("ConvLSTM Reconstruction Error (Test Sequences)")
    plt.legend()
    plot_path = os.path.join(GRAPHS_DIR, "convlstm_test_error.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved graph: {plot_path}")

    # Save anomaly last-frames
    saved = 0
    max_save = 30
    for i, is_anom in enumerate(anomalies):
        if not is_anom:
            continue
        out_path = os.path.join(ANOMALY_FRAMES_DIR, f"convlstm_anom_seq_{i:06d}_err_{test_errors[i]:.6f}.png")
        save_frame_rgb01(last_frames[i], out_path, GRAYSCALE)
        saved += 1
        if saved >= max_save:
            break

    print(f"\nSaved {saved} anomaly frames to: {ANOMALY_FRAMES_DIR}")
    print("Done ✅")


if __name__ == "__main__":
    main()
