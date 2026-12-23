# Installing the Smart Parking Occupancy System in a Real Parking Lot

This short engineering note outlines the practical hardware, environmental, calibration, and privacy considerations required to deploy the Project 38 occupancy detector outside an academic dataset.

## 1. Camera Placement and Optics
- **Mounting height and elevation angle:** Mount the camera at **8–15 meters** above ground (light pole or rooftop parapet) at a **35°–60° downward tilt**. Steeper angles minimize vehicle-to-vehicle occlusion so SUVs or vans do not hide adjacent compact cars.
- **Fixed focal length and weatherproofing:** Use a fixed-lens **IP66/IP67** outdoor PoE (Power over Ethernet) camera (1080p–4K). Avoid auto-zoom PTZ cameras because any slight pan/tilt drift invalidates the saved `slots.json` polygon coordinates.
- **Glare and night vision:** Add a sun hood and a circular polarizing filter to cut windshield reflections. Pair the camera with lot LED lighting or built-in **IR illumination** for nighttime occupancy detection, and include night frames in fine-tuning.

## 2. Edge Compute vs. Cloud Architecture
- **On-site edge inference (recommended):** Because slot occupancy only needs to update every **2–5 seconds**, a low-power edge device such as a **Raspberry Pi 5** or **NVIDIA Jetson Orin Nano** running the exported **float16 TFLite MobileNetV2** model can classify 50–100 slot patches in under 300 ms without streaming high-bandwidth video to the cloud.
- **Bandwidth savings:** Only lightweight JSON occupancy payloads (`{"free": 14, "occupied": 36, "timestamp": "..."}`) are sent to entrance LED signage or a mobile web dashboard.

## 3. Calibration, Drift, and Reliability
- **Initial polygon mapping:** During installation, capture one clear daytime frame and run `annotate_slots.py` to generate the site-specific `slots.json`.
- **Handling camera drift:** High winds or pole vibration can shift the frame by several pixels over months. Run an automated weekly alignment check using static ground landmarks (curbs, painted arrows) with ORB/homography matching to re-align polygons automatically.
- **Temporal smoothing:** Require **3 consecutive frame agreements** (e.g., 6–10 seconds) before flipping a slot's status from Free to Occupied or vice versa. This eliminates flicker caused by passing cars, pedestrians, or moving tree shadows.

## 4. Known Failure Modes and Mitigations
- **Harsh cast shadows & wet asphalt:** Mitigate via weather-augmented fine-tuning (random shadows, brightness/contrast jitter, blur) and by preferring MobileNetV2 over raw color-histogram SVM.
- **Oversize vehicles straddling two stalls:** Flag adjacent low-confidence slots when a single large vehicle crosses a painted boundary line.

## 5. Privacy and Compliance
- **Zero PII retention:** Discard raw camera frames in RAM immediately after patch classification; never store identifiable footage unless covered by posted CCTV signage and local retention laws.
- **Low-resolution patches:** Cropping and downsampling each stall to `128×128` pixels naturally prevents license-plate or facial readability in stored analytics logs.
