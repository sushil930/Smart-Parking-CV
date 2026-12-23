# Project 38: Smart Parking Slot Occupancy Detection

A lightweight, two-model computer vision pipeline comparing **classical OpenCV features + SVM** against **fine-tuned MobileNetV2 (TensorFlow/Keras)** on the **PKLot** dataset, paired with a **Gradio** live availability interface. Designed so heavy dataset access and GPU training run on **Kaggle** while local annotation and inference stay effortless on an 8 GB RAM laptop.

## Repository Structure

```text
smart-parking/
├── notebooks/
│   └── kaggle_train_eval.ipynb   # End-to-end Kaggle GPU training & 4 experiments
├── src/
│   ├── annotate_slots.py         # Local OpenCV click-to-draw polygon tool
│   ├── extract_patches.py        # Perspective warp + PKLot manifest builder
│   ├── features_svm.py           # Canny edge density + HSV/RGB histograms + SVM
│   ├── model_mobilenet.py        # Keras MobileNetV2 2-stage fine-tuning + weather aug
│   ├── evaluate.py               # Accuracy/F1 tables + failure contact sheets
│   └── overlay.py                # Free-slot aggregation + green/red overlays
├── app.py                        # Gradio live image & video demo
├── docs/deployment_note.md       # Real-world parking lot installation note
└── requirements.txt
```

## Quickstart Workflow

### 1. Define Slot Polygons Locally (8 GB RAM friendly)
Download **one** overhead PKLot frame (`data/sample_frame.jpg`) and mark parking stalls:
```bash
pip install opencv-python numpy
python src/annotate_slots.py --image data/sample_frame.jpg --out data/slots.json
```
- Click 4 corners per slot (`u` undoes, `r` resets, `s` saves `data/slots.json`, `q` quits).

### 2. Train & Run All 4 Experiments on Kaggle GPU
1. Create a new Kaggle Notebook with **Accelerator: GPU T4 x2** and **Internet: On**.
2. Click **Add Input** and attach the **PKLot** dataset (no local download required).
3. Upload `notebooks/kaggle_train_eval.ipynb` (and optionally the `src/` folder as a private Kaggle dataset, or run the self-contained notebook directly).
4. Run all cells to generate:
   - `models/svm_parking.joblib` & `models/mobilenetv2_parking.keras` (+ `.tflite`)
   - `results/exp1_svm_vs_mobilenet.md/.csv`
   - `results/exp2_cross_condition.md/.csv`
   - `results/exp3_resolution_ablation.md/.csv`
   - `results/exp4_failure_cases.png`

### 3. Launch the Gradio Live Availability Demo
Run directly in Kaggle (`demo.launch(share=True)`) to record your submission demo video, or locally after downloading the two model files into `models/`:
```bash
pip install -r requirements.txt
python app.py
```
