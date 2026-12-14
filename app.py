import math
from datetime import datetime
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from scripts.preprocess import (
    EMOTION_NAMES,
    extract_face_crops,
    load_face_detector,
    preprocess_data,
)

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
MODEL_PATH = RESULTS_DIR / "model" / "final_emotion_model.keras"
if not MODEL_PATH.is_file():
    MODEL_PATH = RESULTS_DIR / "final_emotion_model.keras"
DATA_PATH = ROOT_DIR / "data" / "test.csv"

st.set_page_config(
    page_title="Emotions Detector",
    layout="wide",
)


@st.cache_resource
def load_model(model_path):
    import keras

    return keras.models.load_model(model_path)


@st.cache_resource
def get_face_detector():
    return load_face_detector()


@st.cache_data
def load_private_test_data(dataset_path):
    data = pd.read_csv(
        dataset_path,
        usecols=lambda column: column.strip() in {"emotion", "Usage", "pixels"},
    )
    data.columns = data.columns.str.strip()
    required = {"emotion", "Usage", "pixels"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    private_test = data.loc[
        data["Usage"] == "PrivateTest", ["emotion", "pixels"]
    ]
    if private_test.empty:
        raise ValueError("The dataset has no PrivateTest examples")
    processed = preprocess_data(private_test)
    images = np.stack(processed["pixels"].to_numpy())
    labels = processed["emotion"].to_numpy(dtype=np.int64)
    return images, labels


def decode_image(contents):
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the image. Try a JPEG or PNG file.")
    return image


def predict_frame(model, frame):
    _, face_crops = extract_face_crops(frame, get_face_detector())
    if not face_crops:
        return []
    batch = np.stack([crop for _, crop in face_crops]).astype(np.float32)
    batch = batch[..., None] / 255.0
    probabilities = model.predict(batch, verbose=0)
    return [
        {"box": box, "crop": crop, "probabilities": probability}
        for (box, crop), probability in zip(face_crops, probabilities)
    ]


def annotate_frame(frame, predictions):
    annotated = frame.copy()
    for prediction in predictions:
        x, y, width, height = prediction["box"]
        probabilities = prediction["probabilities"]
        emotion = EMOTION_NAMES[int(np.argmax(probabilities))]
        label = f"{emotion} {float(np.max(probabilities)):.0%}"
        cv2.rectangle(
            annotated,
            (x, y),
            (x + width, y + height),
            (0, 200, 0),
            2,
        )
        cv2.putText(
            annotated,
            label,
            (x, max(y - 8, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 200, 0),
            2,
        )
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


def show_prediction(frame, predictions):
    image_column, results_column = st.columns([1.2, 1])
    if not predictions:
        image_column.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            caption="Input image",
            width="stretch",
        )
        results_column.warning("No face detected. Try a clearer, front-facing image.")
        return

    image_column.image(
        annotate_frame(frame, predictions),
        caption="Detected faces and predicted emotions",
        width="stretch",
    )
    for index, prediction in enumerate(predictions, 1):
        probabilities = prediction["probabilities"]
        best_index = int(np.argmax(probabilities))
        results_column.metric(
            f"Face {index}",
            EMOTION_NAMES[best_index],
            f"{float(probabilities[best_index]):.1%} confidence",
        )
        results_column.bar_chart(
            pd.Series(probabilities, index=EMOTION_NAMES),
            y_label="Probability",
        )


def analyze_video(video_bytes, filename, model, image_placeholder, progress_bar):
    suffix = Path(filename).suffix or ".mp4"
    temporary_path = None
    capture = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary.write(video_bytes)
            temporary_path = Path(temporary.name)

        capture = cv2.VideoCapture(str(temporary_path))
        if not capture.isOpened():
            raise RuntimeError(
                "OpenCV could not decode this video. Try MP4 (H.264) or upload a "
                "different recording."
            )
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
            raise RuntimeError("The video does not report a usable frame rate or length.")

        duration = frame_count / fps
        seconds_to_analyze = min(20, math.ceil(duration))
        crops = []
        rows = []
        detector = get_face_detector()

        for second in range(seconds_to_analyze):
            prediction = None
            frame_for_display = None
            # Try several frames in each second so one missed detection does not discard the whole second.
            for offset in (0.0, 0.25, 0.5, 0.75):
                timestamp = second + offset
                if timestamp >= duration:
                    break
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ok, frame = capture.read()
                if not ok:
                    continue
                frame_predictions = predict_frame(model, frame)
                if frame_predictions:
                    prediction = max(
                        frame_predictions,
                        key=lambda item: item["box"][2] * item["box"][3],
                    )
                    frame_for_display = (frame, frame_predictions)
                    break

            if prediction is not None:
                probabilities = prediction["probabilities"]
                best_index = int(np.argmax(probabilities))
                rows.append(
                    {
                        "second": second,
                        "emotion": EMOTION_NAMES[best_index],
                        "confidence": float(probabilities[best_index]),
                        **dict(zip(EMOTION_NAMES, probabilities.tolist())),
                    }
                )
                crops.append(prediction["crop"])
                image_placeholder.image(
                    annotate_frame(*frame_for_display),
                    caption=f"Video sample at second {second}",
                    width="stretch",
                )
            progress_bar.progress((second + 1) / max(seconds_to_analyze, 1))

        output_dir = (
            RESULTS_DIR
            / "preprocessing_test"
            / f"streamlit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, crop in enumerate(crops):
            image_path = output_dir / f"image{index}.png"
            if not cv2.imwrite(str(image_path), crop):
                raise OSError(f"Could not save preprocessed image: {image_path}")
        return rows, output_dir, duration
    finally:
        if capture is not None:
            capture.release()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def show_project_overview():
    st.title("Emotions Detector")
    st.write(
        "A computer-vision demo that detects faces and classifies expressions "
        "with a seven-class CNN. Predictions are model estimates, not a reliable "
        "measure of a person's internal emotional state."
    )

    saved_accuracy = None
    metrics_path = RESULTS_DIR / "model" / "metrics.csv"
    if not metrics_path.is_file():
        metrics_path = RESULTS_DIR / "metrics.csv"
    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        if "test_accuracy" in metrics.columns and not metrics.empty:
            saved_accuracy = float(metrics.loc[0, "test_accuracy"])

    first, second, third = st.columns(3)
    first.metric("Emotion classes", "7")
    second.metric("Model input", "48 × 48 grayscale")
    third.metric(
        "Saved PrivateTest accuracy",
        f"{saved_accuracy:.1%}" if saved_accuracy is not None else "Not available",
    )

    st.subheader("How it works")
    st.markdown(
        """
        1. OpenCV finds face regions with a Haar cascade.
        2. Each face is converted to grayscale, resized to 48 × 48, and scaled
           to the range 0–1.
        3. A CNN predicts Angry, Disgust, Fear, Happy, Sad, Surprise, or Neutral.

        Training uses the official `Training` split, selects a checkpoint with
        `PublicTest`, and reports final performance on the untouched
        `PrivateTest` split.
        """
    )
    
    with st.expander("Model architecture"):
        architecture = RESULTS_DIR / "model" / "final_emotion_model_arch.txt"
        if not architecture.is_file():
            architecture = RESULTS_DIR / "final_emotion_model_arch.txt"
        if architecture.is_file():
            st.text(architecture.read_text(encoding="utf-8"))
        else:
            st.info("Architecture summary is not available yet.")

    left, right = st.columns(2)
    for column, filename, title in (
        (left, "learning_curves.png", "Learning curves"),
        (right, "tensorboard.png", "TensorBoard training monitor"),
    ):
        image_path = RESULTS_DIR / "model" / filename
        if not image_path.is_file():
            image_path = RESULTS_DIR / filename
        if image_path.is_file():
            column.image(str(image_path), caption=title, width="stretch")

    confusion_path = RESULTS_DIR / "model" / "confusion_matrix.png"
    if not confusion_path.is_file():
        confusion_path = RESULTS_DIR / "confusion_matrix.png"
    if confusion_path.is_file():
        with st.expander("PrivateTest confusion matrix"):
            st.image(str(confusion_path), width="stretch")


def show_prediction_demo(model):
    st.header("Try the detector")
    st.caption(
        "Choose a browser-camera snapshot, an image, or a recorded video. "
        "Video processing works with uploaded files and does not require WSL "
        "to access a webcam."
    )
    image_tab, camera_tab, video_tab = st.tabs(
        ["Upload image", "Browser camera snapshot", "Analyze video"]
    )

    with image_tab:
        uploaded_image = st.file_uploader(
            "Choose a face image",
            type=("jpg", "jpeg", "png"),
            key="demo_image",
        )
        if uploaded_image is not None:
            try:
                frame = decode_image(uploaded_image.getvalue())
            except ValueError as error:
                st.error(str(error))
            else:
                show_prediction(frame, predict_frame(model, frame))

    with camera_tab:
        camera_image = st.camera_input(
            "Take a snapshot with your browser camera",
            help="Allow camera access in your browser. This works independently "
            "of OpenCV webcam access in WSL.",
        )
        if camera_image is not None:
            try:
                frame = decode_image(camera_image.getvalue())
            except ValueError as error:
                st.error(str(error))
            else:
                show_prediction(frame, predict_frame(model, frame))

    with video_tab:
        st.info(
            "Upload a recording of at least 20 seconds to check the required "
            "one-prediction-per-second video pipeline."
        )
        uploaded_video = st.file_uploader(
            "Choose a video",
            type=("mp4", "avi", "mov", "mkv"),
            key="demo_video",
        )
        if uploaded_video is not None:
            st.video(uploaded_video)
            if st.button("Analyze first 20 seconds", type="primary"):
                image_placeholder = st.empty()
                progress_bar = st.progress(0.0)
                status = st.status("Analyzing video…", expanded=True)
                try:
                    rows, output_dir, duration = analyze_video(
                        uploaded_video.getvalue(),
                        uploaded_video.name,
                        model,
                        image_placeholder,
                        progress_bar,
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    status.update(label="Video analysis failed", state="error")
                    st.error(str(error))
                else:
                    progress_bar.empty()
                    status.update(label="Video analysis complete", state="complete")
                    if not rows:
                        st.warning("No faces were detected in the analyzed video.")
                    else:
                        result_frame = pd.DataFrame(rows).set_index("second")
                        st.subheader("Emotion predictions by second")
                        st.line_chart(result_frame[list(EMOTION_NAMES)])
                        st.dataframe(
                            result_frame[["emotion", "confidence"]].style.format(
                                {"confidence": "{:.0%}"}
                            ),
                            width="stretch",
                        )
                        st.success(
                            f"Saved {len(rows)} 48×48 grayscale face crops to "
                            f"`{output_dir}`."
                        )
                        if duration < 20:
                            st.warning(
                                f"This video is {duration:.1f} seconds long. "
                                "Use a 20-second or longer recording to produce "
                                "20 one-per-second samples."
                            )
                finally:
                    image_placeholder.empty()
                    progress_bar.empty()


def show_model_evaluation(model):
    st.header("Evaluate the trained model")
    st.write(
        "This evaluates the saved CNN directly in the app on FER2013's `PrivateTest` split."
    )
    if not DATA_PATH.is_file():
        st.error(f"Evaluation data not found: {DATA_PATH}")
        return
    if st.button("Run PrivateTest evaluation", type="primary"):
        with st.spinner("Evaluating the PrivateTest split…"):
            images, labels = load_private_test_data(str(DATA_PATH))
            loss, accuracy = model.evaluate(images, labels, verbose=0)
        loss_column, accuracy_column = st.columns(2)
        loss_column.metric("PrivateTest loss", f"{float(loss):.4f}")
        accuracy_column.metric("PrivateTest accuracy", f"{float(accuracy):.2%}")
        if float(accuracy) > 0.60:
            st.success("The model exceeds the project's 60% test-accuracy target.")
        else:
            st.warning("The model is below the project's 60% test-accuracy target.")


if not MODEL_PATH.is_file():
    st.error(
        f"Trained model not found at {MODEL_PATH}. Run `python scripts/train.py` "
        "to create it."
    )
    model = None
else:
    model = load_model(str(MODEL_PATH))

overview_tab, demo_tab, evaluation_tab = st.tabs(
    ["Project overview", "Interactive demo", "Model evaluation"]
)
with overview_tab:
    show_project_overview()
with demo_tab:
    if model is None:
        st.info("Train the CNN to enable predictions.")
    else:
        show_prediction_demo(model)
with evaluation_tab:
    if model is None:
        st.info("Train the CNN to enable evaluation.")
    else:
        show_model_evaluation(model)
