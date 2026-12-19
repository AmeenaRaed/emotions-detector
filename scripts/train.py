#Trained in a cloud GPU :>
 
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
if __package__:
    from scripts.preprocess import EMOTION_NAMES, preprocess_data
else:
    from preprocess import EMOTION_NAMES, preprocess_data

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "test.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "model"
NUM_CLASSES = 7
EPOCHS = 50
BATCH_SIZE = 64

def build_model():
    model = keras.Sequential(
        [
            keras.Input(shape=(48, 48, 1)),
            
            #Augmentation
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.04),
            layers.RandomZoom(0.08),
            
            layers.Conv2D(32, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.2),
            
            layers.Conv2D(64, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.3),
            
            layers.Conv2D(128, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.35),
            
            layers.GlobalAveragePooling2D(), #summary of feature maps
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="emotion_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_split(dataset_path, usage):
    data = pd.read_csv(
        dataset_path,
        usecols=lambda column: column.strip() in {"emotion", "Usage", "pixels"},
    )
    data.columns = data.columns.str.strip()
    required_columns = {"emotion", "Usage", "pixels"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    split = data.loc[data["Usage"] == usage, ["emotion", "pixels"]]
    if split.empty:
        raise ValueError(f"Dataset has no rows for the {usage!r} split")

    processed = preprocess_data(split)
    images = np.stack(processed["pixels"].to_numpy())
    labels = processed["emotion"].to_numpy(dtype=np.int64)
    return images, labels


def load_splits(dataset_path):
    data = pd.read_csv(
        dataset_path,
        usecols=lambda column: column.strip() in {"emotion", "Usage", "pixels"},
    )
    data.columns = data.columns.str.strip()
    required_columns = {"emotion", "Usage", "pixels"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    splits = {}
    for usage in ("Training", "PublicTest", "PrivateTest"):
        split = data.loc[data["Usage"] == usage, ["emotion", "pixels"]]
        if split.empty:
            raise ValueError(f"Dataset has no rows for the {usage!r} split")

        processed = preprocess_data(split)
        images = np.stack(processed["pixels"].to_numpy())
        labels = processed["emotion"].to_numpy(dtype=np.int64)
        splits[usage] = (images, labels)

    return splits


def save_architecture(model, output_path):
    summary = []
    model.summary(print_fn=summary.append)
    description = [
        "Scratch CNN for 48x48 grayscale FER2013 images.",
        "Three convolution blocks (32, 64, and 128 filters) learn increasingly",
        "complex facial features. Batch normalization stabilizes training;",
        "dropout, light training-only augmentation, and early stopping reduce",
        "overfitting. Global average pooling keeps the classifier compact.",
        "",
        "Architecture:",
        "- Three convolution blocks: 32, 64, and 128 filters.",
        "- Batch normalization.",
        "- ReLU activations.",
        "- Max pooling.",
        "- Dropout regularization.",
        "- Global average pooling.",
        "- Dense classification layer.",
        "- Seven-class softmax output.",
        "- Started with the standard small CNN approach: convolution, pooling,",
        "  and a seven-class output for 48x48 grayscale faces.",
        "- Increased the convolution widths through 32, 64, and 128 filters to",
        "  learn features at progressively coarser spatial resolutions.",
        "- Added batch normalization, dropout, and light augmentation to",
        "  regularize the model and reduce overfitting on the relatively small",
        "  facial-expression dataset.",
        "- Used global average pooling instead of flattening all feature maps",
        "  to keep the classifier head compact.",
        "- Early stopping selects the best validation-accuracy checkpoint;",
        "  the untouched PrivateTest split is used only for final evaluation.",
        "",
        "Previous Architecture Iterations",
        "",
        "Several architecture configurations were considered before settling on the final model:",
        "",
        "1. Initial simple CNN: Started with two convolutional blocks using 16 and 32 filters.",
        "   This provided a lightweight baseline but had limited feature-extraction capacity.",
        "",
        "2. Increasing network depth: Expanded the architecture to three convolutional blocks",
        "   with 32, 64, and 128 filters. This allowed the network to learn increasingly",
        "   complex facial features.",
        "",
        "3. Regularization improvements: Introduced dropout and batch normalization to",
        "   improve training stability and reduce overfitting.",
        "",
        "4. Data augmentation: Added random horizontal flipping, rotation, and zoom to",
        "   improve robustness against variations in facial positioning and appearance.",
        "",
        "5. Classifier optimization: Replaced Flattening with Global Average Pooling to",
        "   reduce the number of parameters and limit overfitting.",
        "",
        "The final architecture combines these design improvements, providing sufficient",
        "feature-extraction capacity while keeping the model relatively lightweight.",
        "",
        "The seven output indices follow the FER2013 mapping:",
        ", ".join(f"{index}: {name}" for index, name in enumerate(EMOTION_NAMES)),
        "",
        "The best validation-accuracy checkpoint is selected during training.",
        "",
        *summary,
        "",
    ]
    output_path.write_text("\n".join(description), encoding="utf-8")
    print("\n".join(summary))


def save_learning_curves(history, output_path):
    epochs = range(1, len(history.history["loss"]) + 1)
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))

    loss_axis.plot(epochs, history.history["loss"], label="Training")
    loss_axis.plot(epochs, history.history["val_loss"], label="Validation")
    loss_axis.set_title("Loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.legend()

    accuracy_axis.plot(epochs, history.history["accuracy"], label="Training")
    accuracy_axis.plot(epochs, history.history["val_accuracy"], label="Validation")
    accuracy_axis.set_title("Accuracy")
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def train():
    tf.keras.utils.set_random_seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_splits(DATA_PATH)
    train_images, train_labels = splits["Training"]
    validation_data = splits["PublicTest"]
    test_data = splits["PrivateTest"]

    model = build_model()
    model_path = OUTPUT_DIR / "final_emotion_model.keras"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=OUTPUT_DIR / "logs" / timestamp,
            update_freq="epoch",
        ),
    ]

    save_architecture(model, OUTPUT_DIR / "final_emotion_model_arch.txt")
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    inverse_frequency = len(train_labels) / (
        NUM_CLASSES * np.maximum(class_counts, 1)
    )
    class_weights = np.sqrt(inverse_frequency)
    class_weights /= class_weights.mean()
    class_weights = {
        index: float(weight) for index, weight in enumerate(class_weights)
    }

    history = model.fit(
        train_images,
        train_labels,
        validation_data=validation_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    save_learning_curves(history, OUTPUT_DIR / "learning_curves.png")

    best_model = keras.models.load_model(model_path)
    test_loss, test_accuracy = best_model.evaluate(*test_data, verbose=0)
    pd.DataFrame(
        [{"test_loss": test_loss, "test_accuracy": test_accuracy}]
    ).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    print(f"Accuracy on test set: {test_accuracy:.2%}")
    print(f"Saved model and training artifacts in {OUTPUT_DIR}")


if __name__ == "__main__":
    train()