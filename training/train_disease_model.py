"""
Train a MobileNetV2 PlantVillage classifier and export an ONNX model.

The public PlantVillage dataset can be downloaded from Hugging Face, or a
class-folder dataset can be supplied with --dataset-source directory.
"""

from __future__ import annotations

import argparse
import json
import zipfile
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
    dataset_dir: Path,
) -> tuple[Any, Any, list[str]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face Hub is not installed. Run "
            "`python -m pip install -r requirements-training.txt`."
        ) from exc

    dataset_dir.mkdir(parents=True, exist_ok=True)
    revision = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
    archive_path = Path(
        hf_hub_download(
            repo_id="mohanty/PlantVillage",
            repo_type="dataset",
            filename="data.zip",
            revision=revision,
        )
    )
    data_root = dataset_dir / "extracted"
    color_dir = data_root / "raw" / "color"
    if not color_dir.is_dir():
        data_root.mkdir(parents=True, exist_ok=True)
        root = data_root.resolve()
        with zipfile.ZipFile(archive_path) as archive:
            for entry in archive.infolist():
                target = (data_root / entry.filename).resolve()
                if target != root and root not in target.parents:
                    raise ValueError("PlantVillage archive contains an unsafe path.")
            archive.extractall(data_root)
    if not color_dir.is_dir():
        raise FileNotFoundError(
            f"PlantVillage color images were not found in '{archive_path}'."
        )

    class_names = sorted(path.name for path in color_dir.iterdir() if path.is_dir())
    if len(class_names) != 38:
        raise ValueError(
            f"Expected 38 PlantVillage classes, found {len(class_names)}."
        )
    class_ids = {name: index for index, name in enumerate(class_names)}
    split_paths = {
        split: Path(
            hf_hub_download(
                repo_id="mohanty/PlantVillage",
                repo_type="dataset",
                filename=f"splits/color_{split}.txt",
                revision=revision,
            )
        )
        for split in ("train", "test")
    }

    def dataset_from_split(split_path: Path, shuffle: bool) -> Any:
        image_paths: list[str] = []
        labels: list[int] = []
        with split_path.open(encoding="utf-8") as split_file:
            for line in split_file:
                relative_path = line.strip()
                if not relative_path:
                    continue
                image_path = (data_root / relative_path).resolve()
                if color_dir.resolve() not in image_path.parents:
                    raise ValueError("PlantVillage split contains an unsafe image path.")
                class_name = image_path.parent.name
                if class_name not in class_ids:
                    raise ValueError(
                        f"Unknown PlantVillage class '{class_name}' in {split_path}."
                    )
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"PlantVillage image listed in {split_path} is missing: "
                        f"{image_path}"
                    )
                image_paths.append(str(image_path))
                labels.append(class_ids[class_name])

        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

        def preprocess(image_path: Any, label: Any) -> tuple[Any, Any]:
            image = tf.io.read_file(image_path)
            image = tf.image.decode_image(
                image,
                channels=3,
                expand_animations=False,
            )
            image = tf.image.resize(image, img_size)
            image = tf.cast(image, tf.float32)
            return image, tf.one_hot(label, len(class_names))

        dataset = dataset.map(
            preprocess,
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        if shuffle:
            dataset = dataset.shuffle(
                min(len(image_paths), 4096),
                seed=42,
                reshuffle_each_iteration=True,
            )
        return dataset.batch(batch_size)

    train_ds = dataset_from_split(split_paths["train"], shuffle=True)
    val_ds = dataset_from_split(split_paths["test"], shuffle=False)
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
            "Use --dataset-source plantvillage to download the public dataset, "
            "or provide class folders under --data-dir."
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
            dataset_dir,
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
