# Anomaly Detection in Surveillance Videos using Autoencoders

This project implements anomaly detection in surveillance videos using Convolutional LSTM Autoencoders.

## Project Structure

- `dataset/`: Contains the dataset used for training and testing (UCSD Ped2).
- `models/`: Saved trained models.
- `outputs/`: Output files including anomaly frames, graphs, and processed data.
- `src/`: Source code files.
  - `train_convlstm.py`: Script to train the ConvLSTM autoencoder.
  - `webcam_anomaly_camera_v3.py`: Webcam anomaly detection script.
  - `prepare_sequences.py`: Data preparation utilities.
  - `utils_convlstm.py`: Utility functions.
  - `config_convlstm.py`: Configuration settings.
- `requirements.txt`: Python dependencies.

## Installation

1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`

## Usage

- Train the model: `python src/train_convlstm.py`
- Run anomaly detection: `python src/webcam_anomaly_camera_v3.py`

## Dataset

The project uses the UCSD Ped2 dataset for anomaly detection in pedestrian videos.