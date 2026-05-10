import os
from config_convlstm import (
    DATASET_PATH, DATA_OUT_DIR, OUTPUTS_DIR, MODELS_DIR, GRAPHS_DIR, ANOMALY_FRAMES_DIR,
    FRAME_SIZE, GRAYSCALE, SEQ_LEN, STRIDE, LIMIT_FRAMES
)
from utils_convlstm import ensure_dir, load_ucsd_clips_as_frames, make_sequences_from_clips, save_npy

TRAIN_DIR = os.path.join(DATASET_PATH, "Train")
TEST_DIR = os.path.join(DATASET_PATH, "Test")

def main():
    ensure_dir(OUTPUTS_DIR)
    ensure_dir(DATA_OUT_DIR)
    ensure_dir(MODELS_DIR)
    ensure_dir(GRAPHS_DIR)
    ensure_dir(ANOMALY_FRAMES_DIR)

    if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(TEST_DIR):
        raise FileNotFoundError(
            f"Dataset not found.\nExpected:\n{TRAIN_DIR}\n{TEST_DIR}\n"
            f"Make sure UCSD_Ped2/Train and UCSD_Ped2/Test exist in the project root."
        )

    print("✅ Loading TRAIN clips (normal)...")
    train_clips = load_ucsd_clips_as_frames(TRAIN_DIR, FRAME_SIZE, grayscale=GRAYSCALE, limit_frames=LIMIT_FRAMES)
    print(f"Train clips loaded: {len(train_clips)}")

    print("✅ Making TRAIN sequences...")
    X_train, _ = make_sequences_from_clips(train_clips, SEQ_LEN, STRIDE)
    print(f"X_train sequences: {X_train.shape}")

    print("✅ Loading TEST clips (normal + anomaly)...")
    test_clips = load_ucsd_clips_as_frames(TEST_DIR, FRAME_SIZE, grayscale=GRAYSCALE, limit_frames=LIMIT_FRAMES)
    print(f"Test clips loaded: {len(test_clips)}")

    print("✅ Making TEST sequences...")
    X_test, last_frames = make_sequences_from_clips(test_clips, SEQ_LEN, STRIDE)
    print(f"X_test sequences: {X_test.shape}")
    print(f"Last frames: {last_frames.shape}")

    train_path = os.path.join(DATA_OUT_DIR, "X_train_seq.npy")
    test_path = os.path.join(DATA_OUT_DIR, "X_test_seq.npy")
    last_path = os.path.join(DATA_OUT_DIR, "X_test_last_frames.npy")

    save_npy(train_path, X_train)
    save_npy(test_path, X_test)
    save_npy(last_path, last_frames)

    print("\n🎉 Saved:")
    print(f" - {train_path}")
    print(f" - {test_path}")
    print(f" - {last_path}")
    print("\nNext: python src\\train_convlstm.py")

if __name__ == "__main__":
    main()
