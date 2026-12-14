# Emotions Detector
Classifies facial expressions into Angry, Disgust, Fear, Happy, Sad, Surprise,
and Neutral. The project uses a scratch-built CNN for 48x48 grayscale FER2013
faces and OpenCV's Haar cascade to find faces in images and video.

## Setup

From the repository root, install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python scripts/train.py
```

The source `data/test.csv` includes FER2013's official `Usage` labels.
`Training` is used for fitting, `PublicTest` for validation and checkpoint
selection, and `PrivateTest` only for final evaluation.

The model uses three convolution blocks (32, 64, and 128 filters), batch
normalization, dropout, light augmentation, global average pooling, and a
seven-class softmax output. Early stopping saves the best validation-accuracy
checkpoint. The architecture notes explain the design decisions.

A training run saves the model and architecture summary under `results/model/`.
TensorBoard event logs are written under `results/model/logs/`. A TensorBoard screenshot is in `results/tensorboard.png`.
`results/` includes a classification report, metrics, and the confusion matrix

Start TensorBoard with:

```bash
tensorboard --logdir results/model/logs
```

## Evaluate

Evaluate the saved model on the held-out `PrivateTest` split:

```bash
python scripts/predict.py
```

For loss and accuracy details, run:

```bash
python scripts/validation_loss_accuracy.py
```

Both commands accept `--model`, `--data`, and `--split` options. Evaluation
defaults to `PrivateTest`; `PublicTest` is available for validation checks.

## Interactive demo

```bash
streamlit run app.py
```

The app is the main demo: it shows the project approach and training artifacts,
predicts from uploaded images or browser-camera snapshots, evaluates the model
on `PrivateTest`, and analyzes the first 20 seconds of an uploaded video. Video
predictions are made in the app, once per second; detected face crops are saved
as 48x48 grayscale PNGs under `results/preprocessing_test/`.

```bash
python scripts/predict_live_stream.py
python scripts/predict_live_stream.py --video path/to/video.mp4
```
