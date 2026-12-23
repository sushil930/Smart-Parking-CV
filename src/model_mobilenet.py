"""TensorFlow / Keras MobileNetV2 fine-tuning pipeline with weather augmentation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _apply_weather_augmentation(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Simulate real parking-lot lighting, rain haze, and cast shadows in tf.data."""
    img = tf.cast(image, tf.float32)

    # Random brightness and contrast shift (sunny glare vs. overcast/rainy dimness)
    img = tf.image.random_brightness(img, max_delta=45.0)
    img = tf.image.random_contrast(img, lower=0.65, upper=1.35)
    img = tf.image.random_saturation(img, lower=0.6, upper=1.3)

    # Random horizontal flip
    img = tf.image.random_flip_left_right(img)

    # Synthetic cast shadow band (40% probability)
    def add_shadow(x: tf.Tensor) -> tf.Tensor:
        shape = tf.shape(x)
        h, w = shape[0], shape[1]
        y1 = tf.random.uniform([], 0, h // 2, dtype=tf.int32)
        y2 = tf.random.uniform([], h // 2, h, dtype=tf.int32)
        x1 = tf.random.uniform([], 0, w // 2, dtype=tf.int32)
        x2 = tf.random.uniform([], w // 2, w, dtype=tf.int32)
        ys = tf.range(h)[:, None]
        xs = tf.range(w)[None, :]
        mask = tf.cast((ys >= y1) & (ys <= y2) & (xs >= x1) & (xs <= x2), tf.float32)[..., None]
        darkening = tf.random.uniform([], 0.45, 0.75)
        return x * (1.0 - mask * (1.0 - darkening))

    img = tf.cond(tf.random.uniform([]) < 0.4, lambda: add_shadow(img), lambda: img)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label


def build_tf_dataset(
    file_paths: Sequence[str],
    labels: Sequence[int],
    img_size: int = 128,
    batch_size: int = 32,
    shuffle: bool = False,
    augment_weather: bool = False,
    source_resize: int | None = None,
) -> tf.data.Dataset:
    """Build a memory-safe streaming tf.data.Dataset from image file paths.

    If `source_resize` is set (e.g., 32 or 64), images are downsampled first and then
    resized to `img_size` (e.g., 96 or 128) for the patch-resolution ablation experiment.
    """
    paths_ds = tf.data.Dataset.from_tensor_slices((list(file_paths), list(labels)))
    if shuffle:
        paths_ds = paths_ds.shuffle(buffer_size=min(len(file_paths), 4096), seed=42)

    def _load(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        if source_resize is not None and source_resize != img_size:
            img = tf.image.resize(img, [source_resize, source_resize], method="area")
        img = tf.image.resize(img, [img_size, img_size], method="bilinear")
        return img, tf.cast(label, tf.float32)

    ds = paths_ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if augment_weather:
        ds = ds.map(_apply_weather_augmentation, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_mobilenetv2_classifier(
    img_size: int = 128,
    dropout_rate: float = 0.25,
    weights: str | None = "imagenet",
) -> Tuple[keras.Model, keras.Model]:
    """Create a Keras MobileNetV2 binary classifier (0=Free, 1=Occupied)."""
    inputs = keras.Input(shape=(img_size, img_size, 3), name="slot_rgb")
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="occupancy_prob")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Parking")
    return model, base_model


def train_mobilenetv2_two_stage(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    img_size: int = 128,
    stage1_epochs: int = 6,
    stage2_epochs: int = 6,
    unfreeze_layers: int = 25,
    save_path: str | Path | None = None,
) -> Tuple[keras.Model, Dict[str, List[float]]]:
    """Two-stage MobileNetV2 fine-tuning: frozen head warmup followed by top-layer unfreezing."""
    model, base_model = build_mobilenetv2_classifier(img_size=img_size)

    # Stage 1: Train classification head with frozen ImageNet backbone
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    cb1 = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=stage1_epochs, callbacks=cb1, verbose=1)

    # Stage 2: Unfreeze top convolutional blocks for fine-tuning
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    cb2 = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-6),
    ]
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=stage2_epochs, callbacks=cb2, verbose=1)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save(out)

    history = {
        k: list(h1.history.get(k, [])) + list(h2.history.get(k, []))
        for k in ("loss", "val_loss", "accuracy", "val_accuracy")
    }
    return model, history


def export_tflite_model(keras_model: keras.Model, tflite_path: str | Path) -> Path:
    """Export float16-quantized TFLite model for ultra-lightweight 8 GB RAM CPU inference."""
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    out = Path(tflite_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tflite_bytes)
    return out


def predict_keras_patches(
    model: keras.Model,
    patches_bgr: list[np.ndarray],
    img_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Batch-predict occupancy labels (0=Free, 1=Occupied), probabilities, and ms/slot."""
    if not patches_bgr:
        return np.array([], dtype=int), np.array([], dtype=float), 0.0

    t0 = time.perf_counter()
    batch = np.stack(
        [cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2RGB), (img_size, img_size)) for p in patches_bgr],
        axis=0,
    ).astype(np.float32)
    probs = model.predict(batch, verbose=0).reshape(-1)
    preds = (probs >= 0.5).astype(int)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(patches_bgr)
    return preds, probs, elapsed_ms
