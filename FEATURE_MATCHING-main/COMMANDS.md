# IRoC-U Pipeline Execution Commands

This is a quick-reference cheat sheet for running the perception pipeline under different modes and scenarios.

## 1. Video File Mode
Run the pipeline on a recorded drone video file. This is the standard offline testing mode.
```powershell
python main_feature_extraction.py --input input/your_test_video.mp4
```

## 2. Image Folder Mode
Run the pipeline on a directory of extracted images. 
*Note: This mode automatically utilizes `processed_log.json` to save your progress so it can resume if a crash occurs.*
```powershell
python main_feature_extraction.py --images path/to/image_folder/
```

## 3. Image Folder Mode (Force Restart)
If you want to clear the crash-recovery log and force the script to re-process every image in the folder from scratch, append the `--reset-log` flag:
```powershell
python main_feature_extraction.py --images path/to/image_folder/ --reset-log
```

---

## 4. Live Drone Camera (Future Hardware Integration)

When you are ready to mount this to the drone or base station for the physical hardware tests, you will edit the script to capture live video feeds instead of local files.

**Running physically on the drone's companion computer (Raspberry Pi/Jetson):**
Modify `main_feature_extraction.py` to use camera `0`:
```python
# Change this in the code:
cap = cv2.VideoCapture(0)
```
Then run the script normally (no `--input` argument required once hardcoded).

**Running on the Base Station (Streaming over WiFi):**
If the drone is streaming video to your laptop via an RTSP stream, point OpenCV to the network URL:
```python
# Change this in the code:
cap = cv2.VideoCapture("rtsp://<DRONE_IP>:8554/live")
```
