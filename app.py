"""Gradio Live Parking Slot Occupancy Detection App (Project 38).

Runs on Kaggle (with share=True) or locally on an 8 GB RAM laptop:
    python app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import gradio as gr
import numpy as np

from src.features_svm import load_svm_model, predict_svm_patches
from src.overlay import process_frame, process_video

DEFAULT_SVM_PATH = Path("models/svm_parking.joblib")
DEFAULT_KERAS_PATH = Path("models/mobilenetv2_parking.keras")
DEFAULT_SLOTS_PATH = Path("data/slots.json")

_MODEL_CACHE: Dict[str, object] = {}


def _get_svm():
    if "svm" not in _MODEL_CACHE:
        if not DEFAULT_SVM_PATH.exists():
            raise gr.Error(f"SVM model not found at {DEFAULT_SVM_PATH}. Train and place it in models/ first.")
        _MODEL_CACHE["svm"] = load_svm_model(DEFAULT_SVM_PATH)
    return _MODEL_CACHE["svm"]


def _get_keras():
    if "keras" not in _MODEL_CACHE:
        if not DEFAULT_KERAS_PATH.exists():
            raise gr.Error(
                f"MobileNetV2 model not found at {DEFAULT_KERAS_PATH}. Train on Kaggle and place it in models/ first."
            )
        import tensorflow as tf

        _MODEL_CACHE["keras"] = tf.keras.models.load_model(DEFAULT_KERAS_PATH)
    return _MODEL_CACHE["keras"]


def _load_slots_input(slots_file) -> List[Dict]:
    if slots_file is not None:
        path = Path(slots_file.name if hasattr(slots_file, "name") else str(slots_file))
    elif DEFAULT_SLOTS_PATH.exists():
        path = DEFAULT_SLOTS_PATH
    else:
        raise gr.Error("Upload a slots.json file (or place data/slots.json in the project folder).")
    payload = json.loads(path.read_text(encoding="utf-8"))
    slots = payload.get("slots", [])
    if not slots:
        raise gr.Error("No slot polygons found in slots.json.")
    return slots


def _make_predictor(model_choice: str, threshold: float):
    if model_choice == "Classical SVM (Edge + Color)":
        svm = _get_svm()

        def _pred(patches: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
            _, probs, ms = predict_svm_patches(svm, patches, size=(64, 64))
            return (probs >= threshold).astype(int), probs, ms

        return _pred, (64, 64), "SVM"

    from src.model_mobilenet import predict_keras_patches

    keras_model = _get_keras()

    def _pred(patches: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, float]:
        _, probs, ms = predict_keras_patches(keras_model, patches, img_size=128)
        return (probs >= threshold).astype(int), probs, ms

    return _pred, (128, 128), "MobileNetV2"


def run_image_inference(image_rgb: np.ndarray, slots_file, model_choice: str, threshold: float):
    if image_rgb is None:
        raise gr.Error("Please upload an overhead parking lot image.")
    slots = _load_slots_input(slots_file)
    predict_fn, patch_size, label = _make_predictor(model_choice, threshold)

    frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    annotated_bgr, stats, ms_per_slot = process_frame(
        frame_bgr, slots, predict_fn, patch_size=patch_size, model_label=label
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    summary = (
        f"**Free Slots:** {stats['free']} / {stats['total']}  |  "
        f"**Occupied:** {stats['occupied']}  |  "
        f"**Inference:** {ms_per_slot:.2f} ms/slot ({label})"
    )
    return annotated_rgb, summary


def run_video_inference(video_path: str, slots_file, model_choice: str, threshold: float, stride: int):
    if not video_path:
        raise gr.Error("Please upload a parking lot video clip.")
    slots = _load_slots_input(slots_file)
    predict_fn, patch_size, label = _make_predictor(model_choice, threshold)

    tmp_out = Path(tempfile.mkdtemp()) / "parking_live_demo.mp4"
    out_path = process_video(
        video_path,
        tmp_out,
        slots,
        predict_fn,
        patch_size=patch_size,
        model_label=label,
        every_n_frames=int(stride),
    )
    return str(out_path)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Smart Parking Slot Occupancy Detection (Project 38)") as demo:
        gr.Markdown(
            "# Smart Parking Slot Occupancy Detection\n"
            "Upload an overhead parking lot frame or video clip with your `slots.json` polygon file "
            "to compare **Classical SVM** against fine-tuned **MobileNetV2 (Keras)**."
        )

        with gr.Row():
            model_choice = gr.Radio(
                choices=["MobileNetV2 (Keras)", "Classical SVM (Edge + Color)"],
                value="MobileNetV2 (Keras)",
                label="Classifier",
            )
            threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Occupied Threshold")
            slots_file = gr.File(label="slots.json (optional if data/slots.json exists)", file_types=[".json"])

        with gr.Tabs():
            with gr.Tab("Single Frame Detection"):
                with gr.Row():
                    img_in = gr.Image(type="numpy", label="Overhead Parking Frame")
                    img_out = gr.Image(type="numpy", label="Live Availability Overlay")
                status_md = gr.Markdown("Upload an image and click **Detect Slots**.")
                img_btn = gr.Button("Detect Slots", variant="primary")
                img_btn.click(
                    fn=run_image_inference,
                    inputs=[img_in, slots_file, model_choice, threshold],
                    outputs=[img_out, status_md],
                )

            with gr.Tab("Live Video Demo"):
                with gr.Row():
                    vid_in = gr.Video(label="Parking Lot Video Clip")
                    vid_out = gr.Video(label="Annotated Availability Video")
                stride = gr.Slider(1, 15, value=3, step=1, label="Classify every N frames (faster on CPU)")
                vid_btn = gr.Button("Render Annotated Video", variant="primary")
                vid_btn.click(
                    fn=run_video_inference,
                    inputs=[vid_in, slots_file, model_choice, threshold, stride],
                    outputs=[vid_out],
                )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(share=False)
