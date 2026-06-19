# IRoC-U V2: Base Station Perception Pipeline

This repository contains the Base Station Compute perception pipeline for the ISRO Robotics Challenge (IRoC-U). The pipeline is designed to detect target seeds (e.g., specific craters, rock formations, or landing markers) from aerial drone footage using a highly compute-optimized mathematical correlation strategy.

## Architecture Highlights
The system is built for resource-constrained robotic environments, utilizing a **Hybrid NCC Sliding Window + Deep Learning Fallback** architecture:

1. **Texture Gating (Compute Optimization)**: Calculates the Laplacian variance of every sliding window patch. Blank, uniform textures (like plain sand or sky) are instantly discarded before any heavy mathematical matching occurs, saving massive CPU cycles.
2. **Normalized Cross Correlation (NCC)**: The primary engine. Performs strict pixel-to-pixel correlation against the target seeds, ensuring rigid structural matches.
3. **SuperPoint + LightGlue Fallback**: A deep learning geometric verification gate. If NCC produces false positives on visually similar rocks, this neural network can be toggled on to extract mathematical keypoints and verify the exact physical geometry of the target.
4. **Telemetry Logging**: Frame indices, target coordinates `(x, y)`, and match confidences are logged natively to `.csv` files for downstream path-planning and dashboarding.

---

## Directory Structure
```text
irocv2/
│
├── config.py                     # Centralized configuration (Thresholds, FOV, Gates)
├── main_feature_extraction.py    # Main Offline Video Analysis Entrypoint
├── sp_matcher.py                 # Deep Learning geometric verification module
├── heatmap.py                    # Temporal tracking logic
│
├── input/                        # Place raw drone test videos here (.mp4)
├── references/                   # Place 128x128 target seed images here (.png/.jpg)
└── output/                       # Auto-generated. Stores annotated frames & metrics.csv
```

---

## Installation & Dependencies

The pipeline runs on Python 3.9+. Install the required dependencies:

```bash
pip install opencv-python numpy torch torchvision lightglue ultralytics
```
*(Note: `torch`, `torchvision`, and `lightglue` are only required if `USE_SP = True` is enabled in the config).*

---

## Configuration (`config.py`)
All critical tuning parameters are exposed in `config.py`. 
Before running a flight test, calibrate the following:

- `TEXTURE_MIN`: The Laplacian variance threshold. Set this slightly higher than the variance of flat sand to ignore uniform terrain.
- `NCC_THRESHOLD`: The correlation cutoff (0.0 to 1.0). Lower it (e.g., 0.55) if the drone camera angle is slightly distorted. Raise it (e.g., 0.75) if you are getting false positives on similar rocks.
- `USE_SP`: Toggle to `True` to route candidate patches through the SuperPoint neural network for final geometric verification.

---

## Usage (Offline Batch Analysis)

To run the pipeline on a recorded test video:
```powershell
python main_feature_extraction.py --input input/your_video.mp4
```

**Outputs:**
1. **Live HUD**: A real-time visualizer showing the bounding boxes being drawn over the video feed.
2. **Annotated Frames**: Saved to `output/<seed_name>/frame_XXXX_ncc_0.XX.jpg`.
3. **Telemetry**: A `metrics.csv` generated inside each seed's output folder containing `[frame_id, inliers, time_ms, center_x, center_y]`.

---

## Future: Live Drone Integration
To transition this code from "Offline Analysis" to a Live Drone Feed:
Simply modify the video capture source in `main_feature_extraction.py`. OpenCV natively handles hardware cameras and RTSP network streams.

**If running directly on the Drone (e.g., Raspberry Pi):**
```python
cap = cv2.VideoCapture(0)  # Opens the direct hardware camera
```

**If running on the Base Station (Streaming from Drone via WiFi):**
```python
cap = cv2.VideoCapture("rtsp://<DRONE_IP>:8554/stream")  # Opens the live network stream
```
