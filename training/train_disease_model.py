"""
Train a MobileNetV2 PlantVillage classifier and export an ONNX model.

The public TensorFlow Datasets source can be used directly, or a class-folder
dataset can be supplied with --dataset-source directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "data" / "plantvillage"
MODELS_DIR = BASE_DIR / "models"
KERAS_MODEL_PATH = MODELS_DIR / "disease_detection_model.keras"
BEST_MODEL_PATH = MODELS_DIR / "best_disease_model.keras"
ONNX_MODEL_PATH = MODELS_DIR / "disease_detection_model.onnx"
CLASSES_OUT_PATH = MODELS_DIR / "disease_classes.json"


def _load_plantvillage_dataset(
    tf: Any,
    batch_size: int,
    img_size: tuple[int, int],
) -> tuple[Any, Any, list[str]]:
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow Datasets is not installed. Run "
            "`python -m pip install -r requirements-training.txt`."
        ) from exc

    raw_ds, info = tfds.load(
        "plant_village",
        split="train",
        as_supervised=True,
        with_info=True,
        shuffle_files=True,
    )
    total_examples = int(info.splits["train"].num_examples)
    class_names = list(info.features["label"].names)
    validation_count = max(1, int(total_examples * 0.2))
    shuffled = raw_ds.shuffle(
        min(total_examples, 10000),
        seed=42,
        reshuffle_each_iteration=False,
    )
    validation_raw = shuffled.take(validation_count)
    training_raw = shuffled.skip(validation_count)
    num_classes = len(class_names)
    autotune = tf.data.AUTOTUNE

    def preprocess(image: Any, label: Any) -> tuple[Any, Any]:
        image = tf.image.resize(image, img_size)
        image = tf.cast(image, tf.float32)
        return image, tf.one_hot(label, num_classes)

    train_ds = (
        training_raw
        .shuffle(8192, seed=43, reshuffle_each_iteration=True)
        .map(preprocess, num_parallel_calls=autotune)
        .batch(batch_size)
    )
    val_ds = (
        validation_raw
        .map(preprocess, num_parallel_calls=autotune)
        .batch(batch_size)
    )
    return train_ds, val_ds, class_names


def _load_directory_dataset(
    keras: Any,
    dataset_dir: Path,
    batch_size: int,
    img_size: tuple[int, int],
) -> tuple[Any, Any, list[str]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"PlantVillage dataset directory not found at '{dataset_dir}'. "
            "Use --dataset-source plantvillage to download the public dataset "
            "through TensorFlow Datasets, or provide class folders under --data-dir."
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

    return train_ds, val_ds, list(train_ds.class_names)


def train_disease_classifier(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    dataset_source: str = "directory",
    epochs: int = 10,
    batch_size: int = 32,
    img_size: tuple[int, int] = (224, 224),
) -> None:
    """Train a MobileNetV2 classifier and verify the exported ONNX model."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Run "
            "`python -m pip install -r requirements-training.txt`."
        ) from exc

    if dataset_source == "plantvillage":
        train_ds, val_ds, class_names = _load_plantvillage_dataset(
            tf,
            batch_size,
            img_size,
        )
    elif dataset_source == "directory":
        train_ds, val_ds, class_names = _load_directory_dataset(
            keras,
            dataset_dir,
            batch_size,
            img_size,
        )
    else:
        raise ValueError(f"Unsupported dataset source: {dataset_source}")

    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError(f"Expected at least 2 classes, found {num_classes}.")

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

    inputs = keras.Input(shape=(*img_size, 3), name="leaf_image")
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
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    model = keras.models.load_model(BEST_MODEL_PATH)
    model.save(KERAS_MODEL_PATH)

    final_val_accuracy = float(max(history.history.get("val_accuracy", [0.0])))
    try:
        import tf2onnx
    except ImportError as exc:
        raise RuntimeError(
            "tf2onnx is not installed. Run "
            "`python -m pip install -r requirements-training.txt`."
        ) from exc

    input_signature = (
        tf.TensorSpec((None, *img_size, 3), tf.float32, name="images"),
    )
    tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=13,
        output_path=str(ONNX_MODEL_PATH),
    )

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is not installed. Run "
            "`python -m pip install -r requirements-training.txt`."
        ) from exc

    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    dummy_input = np.zeros((1, *img_size, 3), dtype=np.float32)
    output = session.run(None, {session.get_inputs()[0].name: dummy_input})[0]
    if output.shape != (1, num_classes):
        raise RuntimeError(
            f"Exported ONNX output shape {output.shape} does not match {num_classes} classes."
        )
    if not np.isfinite(output).all() or not np.isclose(output.sum(), 1.0, atol=1e-3):
        raise RuntimeError("Exported ONNX model returned invalid class probabilities.")

    with open(CLASSES_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": class_names,
                "img_size": list(img_size),
                "final_val_accuracy": final_val_accuracy,
                "training_dataset": "PlantVillage",
                "architecture": "MobileNetV2",
            },
            f,
            indent=2,
        )

    print(f"Validation accuracy: {final_val_accuracy:.4f}")
    print(f"Saved ONNX disease model to {ONNX_MODEL_PATH}")
    print(f"Saved class mapping ({num_classes} classes) to {CLASSES_OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ROOTX PlantVillage disease classifier")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--dataset-source",
        choices=["directory", "plantvillage"],
        default="directory",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_disease_classifier(
        dataset_dir=args.data_dir,
        dataset_source=args.dataset_source,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
