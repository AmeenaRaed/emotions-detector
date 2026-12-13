import argparse
from pathlib import Path

if __package__:
    from scripts.validation_loss_accuracy import MODEL_PATH, evaluate
else:
    from validation_loss_accuracy import MODEL_PATH, evaluate

ROOT_DIR = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description="Evaluate the emotion classifier.")
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Path to the trained Keras model",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT_DIR / "data" / "test.csv",
        help="FER2013 CSV with official Usage splits",
    )
    parser.add_argument(
        "--split",
        default="PrivateTest",
        choices=("PublicTest", "PrivateTest"),
        help="Held-out split to evaluate (default: PrivateTest)",
    )
    args = parser.parse_args()

    metrics = evaluate(args.model, args.data, args.split)
    print(f"Accuracy on test set: {metrics['accuracy']:.2%}")


if __name__ == "__main__":
    main()
