from datetime import datetime
from pathlib import Path
import time
import cv2
import keras
import argparse
import numpy as np

if __package__:
    from scripts.preprocess import EMOTION_NAMES, extract_face_crops, load_face_detector
else:
    from preprocess import EMOTION_NAMES, extract_face_crops, load_face_detector

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "results" / "model" / "final_emotion_model.keras"
if not MODEL_PATH.is_file():
    MODEL_PATH = ROOT_DIR / "results" / "final_emotion_model.keras"
OUTPUT_DIR = ROOT_DIR / "results" / "preprocessing_test"

def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict facial emotions from a webcam or recorded video."
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="Recorded video to use instead of a webcam",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=20,
        help="Maximum capture duration in seconds (default: 20)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for 48x48 face crops",
    )
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.duration <= 0:
        raise ValueError("--duration must be greater than zero")
    if not args.model.is_file():
        raise FileNotFoundError(f"Trained model not found: {args.model}")
    if args.video is not None and not args.video.is_file():
        raise FileNotFoundError(f"Input video not found: {args.video}")

    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    if not capture.isOpened():
        capture.release()
        if args.video is None:
            raise RuntimeError(
                "Could not open the webcam. Use `streamlit run app.py` for browser-camera capture, or retry with --video path/to/video.mp4."
            )
        raise RuntimeError(f"Could not open video: {args.video}")

    model = keras.models.load_model(args.model)
    detector = load_face_detector()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS) if args.video else 0
    if args.video and fps <= 0:
        capture.release()
        raise RuntimeError(f"Could not read the frame rate from {args.video}")

    print("Reading video stream ...")
    frame_index = 0
    saved_count = 0
    next_sample_time = 0.0
    started = time.monotonic()
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            elapsed = frame_index / fps if args.video else time.monotonic() - started
            frame_index += 1
            if elapsed >= args.duration:
                break
            if elapsed < next_sample_time:
                continue

            _, faces = extract_face_crops(frame, detector)
            if not faces:
                continue

            _, face = max(faces, key=lambda item: item[0][2] * item[0][3]) #width * height
            
            #image prep -> [batch size, height, width, channels]
            batch = face.astype(np.float32)[None, ..., None] / 255.0
            
            probabilities = model.predict(batch, verbose=0)[0]
            emotion_index = int(np.argmax(probabilities))
            confidence = float(probabilities[emotion_index])

            image_path = args.output_dir / f"image{saved_count}.png"
            if not cv2.imwrite(str(image_path), face):
                raise OSError(f"Could not save preprocessed face image: {image_path}")
            saved_count += 1

            print("\nPreprocessing ...")
            print(
                f"{datetime.now().strftime('%H:%M:%S')}s : "
                f"{EMOTION_NAMES[emotion_index]} , {confidence:.0%}"
            )
            next_sample_time = elapsed + 1.0
    finally:
        capture.release()

    if saved_count == 0:
        raise RuntimeError(
            "No faces were detected. Try a brighter video with a clear, forward-facing face."
        )
    if saved_count < int(args.duration):
        print(
            f"Saved {saved_count} face crop(s); the requested {args.duration:g}-second "
            "duration did not contain a detected face in every second."
        )
    print(f"Saved {saved_count} preprocessed face images to {args.output_dir}")


if __name__ == "__main__":
    main()
