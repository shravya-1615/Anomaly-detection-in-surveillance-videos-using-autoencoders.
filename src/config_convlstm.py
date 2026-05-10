import os

# --------- Paths ----------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(PROJECT_ROOT, "UCSD_Ped2")

OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
DATA_OUT_DIR = os.path.join(OUTPUTS_DIR, "data")
MODELS_DIR = os.path.join(OUTPUTS_DIR, "models")
GRAPHS_DIR = os.path.join(OUTPUTS_DIR, "graphs")
ANOMALY_FRAMES_DIR = os.path.join(OUTPUTS_DIR, "anomaly_frames")

# --------- Data Settings ----------
FRAME_SIZE = 64
GRAYSCALE = False

# Sequence settings (ConvLSTM needs sequences)
SEQ_LEN = 8        # number of frames per sequence
STRIDE = 2          # sliding window step
LIMIT_FRAMES = None # set e.g., 5000 for faster experiments

# --------- Training Settings ----------
EPOCHS = 40 
BATCH_SIZE = 4      # ConvLSTM is heavier; keep small
LEARNING_RATE = 1e-3

# --------- Thresholding ----------
THRESHOLD_K = 5.0   # threshold = mean(train_err) + K*std(train_err)
