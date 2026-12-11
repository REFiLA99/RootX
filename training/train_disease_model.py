"""
ROOTX – SmartFarm AI
Crop Leaf Disease Detection Training Pipeline (TensorFlow / Keras)

Trains an image classification CNN (MobileNetV2 transfer learning) on a PlantVillage-
structured dataset directory:
    data/plantvillage/
        train/
            <class_name_1>/
            <class_name_2>/
            ...
        val/ (optional; if omitted, 20% validation split is created automatically)

Outputs:
    models/disease_detection_model.keras
    models/disease_classes.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "data" / "plantvillage"
MODELS_DIR = BASE_DIR / "models"
MODEL_OUT_PATH = MODELS_DIR / "disease_detection_model.keras"
CLASSES_OUT_PATH = MODELS_DIR / "disease_classes.json"


def train_disease_classifier(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    epochs: int = 10,
    batch_size: int = 32,
    img_size: tuple[int, int] = (224, 224),
) -> None:
    """Train MobileNetV2-based leaf disease classifier using TensorFlow/Keras."""
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Run `python -m pip install tensorflow` first."
        ) from exc

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"PlantVillage dataset directory not found at '{dataset_dir}'.\n"
            "Download the PlantVillage dataset (e.g., from Kaggle: "
            "https://www.kaggle.com/datasets/emmarex/plantdisease or TensorFlow Datasets 'plant_village') "
            "and place class folders under data/plantvillage/train/."
        )

    train_dir = dataset_dir / "train" if (dataset_dir / "train").exists() else dataset_dir
    val_dir = dataset_dir / "val" if (dataset_dir / "val").exists() else None

    if val_dir is not None:
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            image_size=img_size,
            batch_size=batch_size,
            label_mode="categorical",
            shuffle=True,
            seed=42,
        )
        val_ds = keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=img_size,
            batch_size=batch_size,
            label_mode="categorical",
            shuffle=False,
        )
    else:
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=img_size,
            batch_size=batch_size,
            label_mode="categorical",
        )
        val_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=img_size,
            batch_size=batch_size,
            label_mode="categorical",
        )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError(f"Expected at least 2 disease/healthy classes, found {num_classes}.")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.1),
        ],
        name="leaf_augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=(*img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(*img_size, 3))
    x = data_augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="rootx_plantvillage_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_OUT_PATH),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    # Save final best model and class index mapping
    model.save(MODEL_OUT_PATH)
    with open(CLASSES_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": class_names,
                "img_size": list(img_size),
                "final_val_accuracy": float(max(history.history.get("val_accuracy", [0.0]))),
            },
            f,
            indent=2,
        )

    print(f"Saved trained disease detection model to {MODEL_OUT_PATH}")
    print(f"Saved class mapping ({num_classes} classes) to {CLASSES_OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ROOTX Crop Leaf Disease Classifier")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_disease_classifier(dataset_dir=args.data_dir, epochs=args.epochs, batch_size=args.batch_size)
