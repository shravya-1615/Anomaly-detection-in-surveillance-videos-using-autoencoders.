import os
import cv2
import numpy as np
from typing import List, Tuple


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def list_image_files_sorted(folder: str, exts=(".tif", ".tiff", ".jpg", ".jpeg", ".png")) -> List[str]:
    files = []
    for name in os.listdir(folder):
        if name.lower().endswith(exts):
            files.append(os.path.join(folder, name))
    files.sort()
    return files


def load_ucsd_clips_as_frames(root_dir: str, frame_size: int, grayscale: bool = False,
                             limit_frames: int | None = None) -> List[np.ndarray]:
    """
    Loads each clip folder (Train001, Train002, ...) as a separate numpy array of frames.
    Returns: list of arrays, each shape (T, H, W, C), scaled to [0,1]
    """
    clips = []
    total = 0

    clip_names = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    for clip in clip_names:
        clip_dir = os.path.join(root_dir, clip)
        img_files = list_image_files_sorted(clip_dir)

        frames = []
        for fp in img_files:
            img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
            if img is None:
                continue

            img = cv2.resize(img, (frame_size, frame_size), interpolation=cv2.INTER_AREA)

            if grayscale:
                img = img[:, :, None]
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            img = img.astype(np.float32) / 255.0
            frames.append(img)

            total += 1
            if limit_frames is not None and total >= limit_frames:
                break

        if frames:
            clips.append(np.array(frames, dtype=np.float32))

        if limit_frames is not None and total >= limit_frames:
            break

    return clips


def make_sequences_from_clip(clip_frames: np.ndarray, seq_len: int, stride: int) -> np.ndarray:
    """
    clip_frames: (T, H, W, C)
    returns sequences: (N, seq_len, H, W, C)
    """
    T = clip_frames.shape[0]
    sequences = []
    for start in range(0, T - seq_len + 1, stride):
        sequences.append(clip_frames[start:start + seq_len])
    if not sequences:
        return np.empty((0, seq_len) + clip_frames.shape[1:], dtype=np.float32)
    return np.array(sequences, dtype=np.float32)


def make_sequences_from_clips(clips: List[np.ndarray], seq_len: int, stride: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      X: (N, seq_len, H, W, C)
      last_frames: (N, H, W, C) -> last frame of each sequence (for saving anomaly frames)
    """
    all_seq = []
    last_frames = []
    for clip in clips:
        seq = make_sequences_from_clip(clip, seq_len, stride)
        if seq.shape[0] == 0:
            continue
        all_seq.append(seq)
        last_frames.append(seq[:, -1])  # last frame in each sequence

    if not all_seq:
        return (np.empty((0, seq_len, 0, 0, 0), dtype=np.float32),
                np.empty((0, 0, 0, 0), dtype=np.float32))

    X = np.concatenate(all_seq, axis=0)
    L = np.concatenate(last_frames, axis=0)
    return X, L


def mse_seq_error(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    """
    Per-sequence reconstruction error:
    x, x_hat shape: (N, T, H, W, C)
    returns: (N,)
    """
    return np.mean((x - x_hat) ** 2, axis=(1, 2, 3, 4))


def save_npy(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)


def load_npy(path: str) -> np.ndarray:
    return np.load(path)


def save_frame_rgb01(frame_rgb01: np.ndarray, out_path: str, grayscale: bool):
    """
    frame_rgb01: float [0,1], shape (H,W,C)
    saves png
    """
    img = (frame_rgb01 * 255.0).clip(0, 255).astype(np.uint8)
    if grayscale:
        img = img[:, :, 0]
        cv2.imwrite(out_path, img)
    else:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, bgr)
