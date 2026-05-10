import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model
from config_convlstm import (
    DATA_OUT_DIR, MODELS_DIR, GRAPHS_DIR,
    FRAME_SIZE, GRAYSCALE, SEQ_LEN,
    EPOCHS, BATCH_SIZE, LEARNING_RATE
)
from utils_convlstm import ensure_dir, load_npy, save_npy, mse_seq_error


def build_convlstm_autoencoder(seq_len: int, frame_size: int, channels: int) -> Model:
    """
    Input: (T,H,W,C)
    Output: (T,H,W,C) reconstructed sequence
    """
    inp = layers.Input(shape=(seq_len, frame_size, frame_size, channels))

    # Encoder (spatio-temporal)
    x = layers.ConvLSTM2D(32, (3, 3), padding="same", return_sequences=True, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ConvLSTM2D(16, (3, 3), padding="same", return_sequences=True, activation="relu")(x)
    x = layers.BatchNormalization()(x)

    # Bottleneck
    x = layers.ConvLSTM2D(8, (3, 3), padding="same", return_sequences=True, activation="relu")(x)
    x = layers.BatchNormalization()(x)

    # Decoder
    x = layers.ConvLSTM2D(16, (3, 3), padding="same", return_sequences=True, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ConvLSTM2D(32, (3, 3), padding="same", return_sequences=True, activation="relu")(x)
    x = layers.BatchNormalization()(x)

    # Final reconstruction per frame
    out = layers.TimeDistributed(layers.Conv2D(channels, (3, 3), padding="same", activation="sigmoid"))(x)

    model = Model(inp, out, name="convlstm_autoencoder")
    opt = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=opt, loss="mse")
    return model


def main():
    ensure_dir(MODELS_DIR)
    ensure_dir(GRAPHS_DIR)

    train_path = os.path.join(DATA_OUT_DIR, "X_train_seq.npy")
    if not os.path.isfile(train_path):
        raise FileNotFoundError("X_train_seq.npy not found. Run: python src\\prepare_sequences.py")

    X_train = load_npy(train_path)
    if X_train.shape[0] == 0:
        raise ValueError("No training sequences found. Check dataset folders and SEQ_LEN.")

    channels = 1 if GRAYSCALE else 3
    print(f"Loaded X_train: {X_train.shape}")

    model = build_convlstm_autoencoder(SEQ_LEN, FRAME_SIZE, channels)
    model.summary()

    print("✅ Training ConvLSTM autoencoder...")
    hist = model.fit(
        X_train, X_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        shuffle=True
    )

    model_path = os.path.join(MODELS_DIR, "convlstm_autoencoder.keras")
    model.save(model_path)
    print(f"\n🎉 Saved model: {model_path}")

    # Plot loss curve
    plt.figure()
    plt.plot(hist.history["loss"], label="train_loss")
    plt.plot(hist.history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("ConvLSTM Autoencoder Loss")
    plt.legend()
    loss_plot = os.path.join(GRAPHS_DIR, "convlstm_training_loss.png")
    plt.savefig(loss_plot, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved graph: {loss_plot}")

    # Compute training reconstruction errors for threshold baseline
    print("✅ Computing train reconstruction errors...")
    X_hat = model.predict(X_train, batch_size=BATCH_SIZE, verbose=0)
    train_errors = mse_seq_error(X_train, X_hat)

    err_path = os.path.join(MODELS_DIR, "convlstm_train_errors.npy")
    save_npy(err_path, train_errors.astype(np.float32))
    print(f"Saved train errors: {err_path}")

    print("\nNext: python src\\test_convlstm.py")


if __name__ == "__main__":
    main()
