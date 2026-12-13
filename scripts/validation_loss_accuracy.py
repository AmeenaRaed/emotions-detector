import argparse
import keras
from pathlib import Path

if __package__:
    from scripts.train import DATA_PATH, OUTPUT_DIR, load_split
else:
    from train import DATA_PATH, OUTPUT_DIR, load_split

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = OUTPUT_DIR / "final_emotion_model.keras"
if not MODEL_PATH.is_file():
    MODEL_PATH = ROOT_DIR / "results" / "final_emotion_model.keras"

def evaluate(model_path=MODEL_PATH, dataset_path=DATA_PATH, split="PrivateTest"):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    images, labels = load_split(dataset_path, split)
    model = keras.models.load_model(model_path)
    loss, accuracy = model.evaluate(images, labels, verbose=0)
    return {"loss": float(loss), "accuracy": float(accuracy)}


def main():
    parser = argparse.ArgumentParser(
        description="Report loss and accuracy on an official held-out FER2013 split."
    )
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument(
        "--split", choices=("PublicTest", "PrivateTest"), default="PrivateTest"
    )
    args = parser.parse_args()

    metrics = evaluate(args.model, args.data, args.split)
    print(f"{args.split} loss: {metrics['loss']:.4f}")
    print(f"{args.split} accuracy: {metrics['accuracy']:.2%}")


if __name__ == "__main__":
    main()
