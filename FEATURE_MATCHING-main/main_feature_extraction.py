"""
IRoC Perception V2 — main_feature_extraction.py (Offline Batch Analysis)
================================================
THE ONLY FILE YOU RUN:
    python main_feature_extraction.py --input input/test_video.mp4

What it does:
    1. Loads all N reference seed images from references/
    2. Opens the input video.
    3. Extracts features from the seeds (SIFT or SuperPoint).
    4. Processes video frame-by-frame, calculating homography against all seeds.
    5. Saves matching frames (with bounding boxes) into output/<seed_name>/
    6. Appends detection metrics to output/<seed_name>/metrics.csv

Dependencies:
    pip install opencv-python numpy torch torchvision lightglue ultralytics
"""

import cv2
import numpy as np
import os
import time
import argparse
import json
import csv
from pathlib import Path

from config import (
    FRAME_W, FRAME_H, PATCH_SIZE, SP_INLIER_MIN,
    REF_DIR, STRIDE, NCC_THRESHOLD, USE_SP, BLUR_MIN, TEXTURE_MIN,
    PHASH_HAMMING_THRESHOLD, PIXEL_DIFF_THRESHOLD, PROCESSED_LOG_PATH,
    TERRAIN_HUE_MIN, TERRAIN_HUE_MAX, TERRAIN_SAT_MIN, TERRAIN_GLARE_MAX
)
from sp_matcher  import extract_features, find_target_homography
from terrain_gate import is_plausible_terrain
from multiscale_ncc import multiscale_ncc
from heatmap import SpatialTracker

def extract_patches(frame: np.ndarray, patch_size: int, stride: int) -> list[tuple[int, int, np.ndarray]]:
    """
    Extracts all patches from a frame using a sliding window.
    Returns: list of (x, y, patch_bgr) tuples.
    """
    patches = []
    h, w = frame.shape[:2]
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch = frame[y:y+patch_size, x:x+patch_size]
            patches.append((x, y, patch))
    return patches

def is_suspiciously_close_to_existing(px: int, py: int,
                                      confirmed: dict,
                                      min_distance_px: int = 128) -> bool:
    for name, info in confirmed.items():
        dist = ((px - info["pixel_x"])**2 + (py - info["pixel_y"])**2) ** 0.5
        if dist < min_distance_px:
            return True
    return False

# ─────────────────────────────────────────────────────────────────────
# DEDUPLICATION & LOGGING
# ─────────────────────────────────────────────────────────────────────

VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

def phash(img_bgr: np.ndarray, hash_size: int = 16) -> np.ndarray:
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small   = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct     = cv2.dct(small)
    dct_low = dct[:hash_size//4, :hash_size//4].flatten()
    median  = np.median(dct_low)
    return (dct_low > median).astype(np.uint8)

def hamming(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.sum(h1 != h2))

def pixel_diff_score(img1: np.ndarray, img2: np.ndarray) -> float:
    s1 = cv2.resize(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), (64, 64))
    s2 = cv2.resize(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), (64, 64))
    return float(np.mean(np.abs(s1.astype(np.float32) - s2.astype(np.float32))))

def load_processed_log(log_path: str) -> set:
    if not os.path.exists(log_path):
        return set()
    with open(log_path) as f:
        try:
            data = json.load(f)
            return set(data.get("processed", []))
        except:
            return set()

def append_to_log(log_path: str, filename: str):
    processed = load_processed_log(log_path)
    processed.add(filename)
    try:
        with open(log_path, 'w') as f:
            json.dump({"processed": sorted(list(processed))}, f, indent=2)
    except PermissionError as e:
        print(f"[WARN] Permission denied writing processed log {log_path}: {e}")

# ─────────────────────────────────────────────────────────────────────
# LOAD REFERENCES
# ─────────────────────────────────────────────────────────────────────

def load_references(ref_dir: str) -> dict:
    """
    Returns: {name: 128×128 BGR ndarray}
    """
    refs_bgr = {}
    if not os.path.exists(ref_dir):
        print(f"[WARN] Reference directory {ref_dir} does not exist.")
        return refs_bgr
        
    for fname in sorted(os.listdir(ref_dir)):
        if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue
        path = os.path.join(ref_dir, fname)
        img  = cv2.imread(path)
        if img is None:
            print(f"[WARN] Cannot read {path}")
            continue
        img  = cv2.resize(img, (PATCH_SIZE, PATCH_SIZE))
        name = os.path.splitext(fname)[0]
        refs_bgr[name]  = img
        print(f"[REF] Loaded {name}")
    return refs_bgr

# ─────────────────────────────────────────────────────────────────────
# OUTPUT DIRECTORY SETUP
# ─────────────────────────────────────────────────────────────────────

def setup_output_directories(seed_names: list, output_dir="output") -> tuple[dict, dict]:
    """
    Creates output/seed_name/ directories and initializes metrics.csv and telemetry.jsonl
    Returns: (csv_paths, jsonl_paths)
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_paths = {}
    jsonl_paths = {}
    
    for name in seed_names:
        seed_dir = os.path.join(output_dir, name)
        os.makedirs(seed_dir, exist_ok=True)
        csv_path = os.path.join(seed_dir, "metrics.csv")
        csv_paths[name] = csv_path
        
        jsonl_path = os.path.join(seed_dir, "telemetry.jsonl")
        jsonl_paths[name] = jsonl_path
        
        # Write CSV header if it doesn't exist or is empty
        try:
            if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
                with open(csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "frame_id", "inliers", "time_ms", "center_x", "center_y",
                        "skipped_duplicate", "phash_hamming", "pixel_diff",
                        "terrain_gate_passed", "terrain_gate_reason",
                        "ncc_score_128", "ncc_score_256", "ncc_combined",
                        "suspicious_overlap"
                    ])
        except PermissionError as e:
            print(f"[WARN] Permission denied initializing CSV for {name}: {e}")
                
        # Initialize JSONL file
        try:
            if not os.path.exists(jsonl_path):
                with open(jsonl_path, 'w') as f:
                    pass
        except PermissionError as e:
            print(f"[WARN] Permission denied initializing JSONL for {name}: {e}")
                
    return csv_paths, jsonl_paths

# ─────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────

def frame_generator(args, processed_log):
    if args.images:
        if not os.path.isdir(args.images):
            print(f"[ERROR] Image directory {args.images} not found.")
            return
            
        files = sorted([f for f in os.listdir(args.images) if Path(f).suffix.lower() in VALID_EXTENSIONS])
        already_processed = len([f for f in files if f in processed_log])
        print(f"[INFO] Image folder mode: {args.images}")
        print(f"[INFO] Found {len(files)} images. {already_processed} already processed (skipping).")
        print(f"[INFO] Processing {len(files) - already_processed} new images.")
        
        for frame_id, fname in enumerate(files, 1):
            if fname in processed_log:
                print(f"[SKIP] {fname} - already in processed log")
                continue
            path = os.path.join(args.images, fname)
            frame = cv2.imread(path)
            if frame is not None:
                yield frame_id, fname, frame
                
    elif args.input:
        if not os.path.exists(args.input):
            print(f"[ERROR] Input video {args.input} not found.")
            return
            
        cap = cv2.VideoCapture(args.input)
        print(f"[INFO] Starting offline pipeline on {args.input}")
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] Stream ended or video fully processed.")
                break
            frame_id += 1
            yield frame_id, None, frame
        cap.release()


def main():
    parser = argparse.ArgumentParser(description="IRoC-U Perception V2 (Offline Analysis)")
    parser.add_argument("--input", "--test", type=str, dest="input", help="Path to input test video")
    parser.add_argument("--images", type=str, help="Path to folder of images")
    parser.add_argument("--reset-log", action="store_true", help="Clear processed_log.json before starting")
    args = parser.parse_args()

    if not args.input and not args.images:
        print("[ERROR] You must provide either --input or --images")
        return

    if args.reset_log:
        if os.path.exists(PROCESSED_LOG_PATH):
            os.remove(PROCESSED_LOG_PATH)
            
    processed_log = load_processed_log(PROCESSED_LOG_PATH)

    # ── Init ──────────────────────────────────────────────────────────
    refs_bgr = load_references(REF_DIR)
    seed_names = list(refs_bgr.keys())
    
    if not seed_names:
        print("[ERROR] No seed images found in references/ directory. Exiting.")
        return
        
    # Pre-extract features for all N seeds
    print("[INFO] Pre-computing features for target seeds...")
    seed_features = {name: extract_features(refs_bgr[name]) for name in seed_names}
    
    # Pre-compute grayscale references for NCC
    refs_gray = {name: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for name, img in refs_bgr.items()}
    
    # Setup Output Folders
    csv_paths, jsonl_paths = setup_output_directories(seed_names)

    # Initialize Spatial Tracker and confirmed seeds dictionary
    trackers = {name: SpatialTracker(history_size=5, min_confirm=3, max_dist=50.0) for name in seed_names}
    confirmed_seeds = {}

    print(f"[INFO] Hunting for seeds: {seed_names}")
    print("[INFO] Press Q to quit early.")

    prev_kept_frame = None
    prev_phash = None

    for frame_id, fname, raw_frame in frame_generator(args, processed_log):
        # Resize for consistent processing
        frame = cv2.resize(raw_frame, (FRAME_W, FRAME_H))
        t_start = time.time()
        
        # ── Deduplication ──────────────────────────────────────────────
        current_phash = phash(frame)
        is_duplicate = False
        phash_dist = -1
        pixel_diff = -1.0
        
        if prev_kept_frame is not None:
            phash_dist = hamming(current_phash, prev_phash)
            if phash_dist < PHASH_HAMMING_THRESHOLD:
                pixel_diff = pixel_diff_score(frame, prev_kept_frame)
                if pixel_diff < PIXEL_DIFF_THRESHOLD:
                    is_duplicate = True
                    
        if is_duplicate:
            ident = fname if fname else f"frame_{frame_id:04d}"
            print(f"[SKIP] {ident} - duplicate (hamming={phash_dist}, pixel_diff={pixel_diff:.1f})")
            for name in seed_names:
                try:
                    with open(csv_paths[name], 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            frame_id, -1, 0, "", "", "true", phash_dist, round(pixel_diff, 2),
                            "false", "duplicate_skipped", 0.0, 0.0, 0.0, "false"
                        ])
                except PermissionError as e:
                    print(f"[WARN] Permission denied appending duplicate to CSV for {name}: {e}")
                try:
                    with open(jsonl_paths[name], 'a') as f:
                        log_data = {
                            "frame_id": frame_id,
                            "inliers": -1,
                            "time_ms": 0.0,
                            "center_x": None,
                            "center_y": None,
                            "skipped_duplicate": True,
                            "phash_hamming": phash_dist,
                            "pixel_diff": round(pixel_diff, 2) if pixel_diff is not None else None,
                            "terrain_gate_passed": False,
                            "terrain_gate_reason": "duplicate_skipped",
                            "ncc_score_128": 0.0,
                            "ncc_score_256": 0.0,
                            "ncc_combined": 0.0,
                            "suspicious_overlap": False
                        }
                        f.write(json.dumps(log_data) + "\n")
                except PermissionError as e:
                    print(f"[WARN] Permission denied appending duplicate to JSONL for {name}: {e}")
            if fname:
                append_to_log(PROCESSED_LOG_PATH, fname)
            continue
            
        # Keep frame
        prev_kept_frame = frame.copy()
        prev_phash = current_phash

        match_stats = []
        colors = {"seed_a": (0,255,0), "seed_b": (255,165,0), "seed_c": (0,165,255)}
        fallback_colors = [(0,255,0),(255,165,0),(0,165,255),(255,0,255),(0,255,255)]
        hud_vis = frame.copy()

        # ── NCC Sliding Window ─────────────────────────────────────────
        # We will track the best match per seed in this frame
        best_matches = {
            name: {
                "score": 0.0,
                "bbox": None,
                "inliers": -1,
                "terrain_gate_passed": False,
                "terrain_gate_reason": "no_match",
                "ncc_score_128": 0.0,
                "ncc_score_256": 0.0,
                "ncc_combined": 0.0,
                "suspicious_overlap": False
            }
            for name in seed_names
        }
        
        patches = extract_patches(frame, PATCH_SIZE, STRIDE)
        
        for x, y, patch in patches:
            gray_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            
            # Gate 1: Texture/Blur Variance Check
            variance = cv2.Laplacian(gray_patch, cv2.CV_64F).var()
            if variance < BLUR_MIN or variance < TEXTURE_MIN:
                continue  # Skip uniform floor/wall patches
            
            # Module 1: Terrain Gate
            terrain_passed, terrain_reason = is_plausible_terrain(
                patch,
                hue_min=TERRAIN_HUE_MIN,
                hue_max=TERRAIN_HUE_MAX,
                sat_min=TERRAIN_SAT_MIN,
                glare_max_frac=TERRAIN_GLARE_MAX
            )
            if not terrain_passed:
                continue
            
            # Module 2: Multiscale NCC
            for name in seed_names:
                ncc_results = multiscale_ncc(refs_gray[name], patch)
                combined_score = ncc_results["combined"]
                
                if combined_score >= NCC_THRESHOLD:
                    if combined_score > best_matches[name]["score"]:
                        inliers = -1
                        if USE_SP:
                            patch_feats = extract_features(patch)
                            seed_shape = refs_bgr[name].shape
                            _, _, _, inliers = find_target_homography(
                                seed_features[name], patch_feats, seed_shape, min_inliers=SP_INLIER_MIN
                            )
                            if inliers < SP_INLIER_MIN:
                                continue  # SP verification failed
                        
                        best_matches[name] = {
                            "score": combined_score,
                            "bbox": (x, y, PATCH_SIZE, PATCH_SIZE),
                            "inliers": inliers,
                            "terrain_gate_passed": True,
                            "terrain_gate_reason": "ok",
                            "ncc_score_128": ncc_results["score_128"],
                            "ncc_score_256": ncc_results["score_256"],
                            "ncc_combined": combined_score,
                            "suspicious_overlap": False
                        }
                            
        # Calculate time taken for the whole frame processing
        total_ms = round((time.time() - t_start) * 1000, 2)
        
        # ── Draw, Log & Confirm Best Matches ────────────────────────────
        for name in seed_names:
            match = best_matches[name]
            seed_vis = frame.copy()
            col = colors.get(name.lower(), fallback_colors[seed_names.index(name) % len(fallback_colors)])
            
            if match["bbox"] is not None:
                x, y, w, h = match["bbox"]
                score = match["score"]
                inliers = match["inliers"]
                cx, cy = x + w // 2, y + h // 2
                
                # Check for suspicious overlap (Module 3)
                is_suspicious = is_suspiciously_close_to_existing(cx, cy, confirmed_seeds)
                
                # Retrieve matching seed details for logging warnings
                suspicious_name = ""
                suspicious_dist = 0.0
                if is_suspicious:
                    for c_name, c_info in confirmed_seeds.items():
                        if c_name != name:
                            dist = ((cx - c_info["pixel_x"])**2 + (cy - c_info["pixel_y"])**2) ** 0.5
                            if dist < 128:
                                suspicious_name = c_name
                                suspicious_dist = dist
                                break
                
                # Update Spatial Tracker
                tracker = trackers[name]
                tracker.history.append((frame_id, cx, cy))
                if len(tracker.history) > tracker.history_size:
                    tracker.history.pop(0)
                
                close_count = 0
                for (_, hx, hy) in tracker.history:
                    dist = np.hypot(hx - cx, hy - cy)
                    if dist <= tracker.max_dist:
                        close_count += 1
                
                required_confirm = tracker.min_confirm
                if is_suspicious:
                    required_confirm += 1
                    match["suspicious_overlap"] = True
                
                if close_count >= required_confirm:
                    if not tracker.confirmed:
                        print(f"[CONFIRM] Target '{name}' confirmed at pixel ({cx}, {cy})")
                        tracker.confirmed = True
                        confirmed_seeds[name] = {
                            "pixel_x": cx,
                            "pixel_y": cy,
                            "frame_id": frame_id
                        }
                else:
                    if is_suspicious and close_count >= tracker.min_confirm:
                        print(f"[WARN] Suspicious overlap detected: candidate '{name}' at ({cx}, {cy}) is close to confirmed '{suspicious_name}' (distance: {suspicious_dist:.1f}px). Skipping confirmation for this frame to accumulate more heatmap cycles.")
                        tracker.confirmed = False
                
                match_stats.append(f"{name}: NCC={score:.2f}")
                
                # Draw bounding box on seed-specific visual
                cv2.rectangle(seed_vis, (x, y), (x + w, y + h), col, 3)
                label = f"{name} (NCC={score:.2f})"
                if tracker.confirmed:
                    label += " [CONFIRMED]"
                cv2.putText(seed_vis, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                
                # Draw on HUD
                cv2.rectangle(hud_vis, (x, y), (x + w, y + h), col, 3)
                cv2.putText(hud_vis, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                
                # Save the frame
                out_img_path = os.path.join("output", name, f"frame_{frame_id:04d}_ncc_{score:.2f}.jpg")
                try:
                    cv2.imwrite(out_img_path, seed_vis)
                except Exception as e:
                    print(f"[WARN] Failed to write visual output frame: {e}")
                
                # Log to CSV
                try:
                    with open(csv_paths[name], 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            frame_id, inliers, total_ms, cx, cy, "false", phash_dist, round(pixel_diff, 2),
                            "true", "ok",
                            match["ncc_score_128"],
                            match["ncc_score_256"],
                            match["ncc_combined"],
                            "true" if match["suspicious_overlap"] else "false"
                        ])
                except PermissionError as e:
                    print(f"[WARN] Permission denied appending CSV for {name}: {e}")
                
                # Log to JSONL
                try:
                    with open(jsonl_paths[name], 'a') as f:
                        log_data = {
                            "frame_id": frame_id,
                            "inliers": inliers,
                            "time_ms": total_ms,
                            "center_x": cx,
                            "center_y": cy,
                            "skipped_duplicate": False,
                            "phash_hamming": phash_dist,
                            "pixel_diff": round(pixel_diff, 2) if pixel_diff is not None else None,
                            "terrain_gate_passed": True,
                            "terrain_gate_reason": "ok",
                            "ncc_score_128": match["ncc_score_128"],
                            "ncc_score_256": match["ncc_score_256"],
                            "ncc_combined": match["ncc_combined"],
                            "suspicious_overlap": match["suspicious_overlap"]
                        }
                        f.write(json.dumps(log_data) + "\n")
                except PermissionError as e:
                    print(f"[WARN] Permission denied appending JSONL for {name}: {e}")
            else:
                # Log negative to CSV
                try:
                    with open(csv_paths[name], 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            frame_id, -1, total_ms, "", "", "false", phash_dist, round(pixel_diff, 2),
                            "false", "no_match", 0.0, 0.0, 0.0, "false"
                        ])
                except PermissionError as e:
                    print(f"[WARN] Permission denied appending CSV for {name}: {e}")
                try:
                    with open(jsonl_paths[name], 'a') as f:
                        log_data = {
                            "frame_id": frame_id,
                            "inliers": -1,
                            "time_ms": total_ms,
                            "center_x": None,
                            "center_y": None,
                            "skipped_duplicate": False,
                            "phash_hamming": phash_dist,
                            "pixel_diff": round(pixel_diff, 2) if pixel_diff is not None else None,
                            "terrain_gate_passed": False,
                            "terrain_gate_reason": "no_match",
                            "ncc_score_128": 0.0,
                            "ncc_score_256": 0.0,
                            "ncc_combined": 0.0,
                            "suspicious_overlap": False
                        }
                        f.write(json.dumps(log_data) + "\n")
                except PermissionError as e:
                    print(f"[WARN] Permission denied appending JSONL for {name}: {e}")

        # ── Visualisation HUD & Terminal Output ───────────────────────
        ident = fname if fname else f"Frame {frame_id}"
        if match_stats:
            print(f"[PROC] {ident} | Time: {total_ms:.0f}ms | Matches: {', '.join(match_stats)}")
        else:
            print(f"[SEARCH] {ident} | Time: {total_ms:.0f}ms | No targets with NCC > {NCC_THRESHOLD}")

        cv2.putText(hud_vis, f"{ident} | Time {total_ms:.0f}ms", (10, FRAME_H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("IRoC V2 — Offline Video Analysis", hud_vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
        if fname:
            append_to_log(PROCESSED_LOG_PATH, fname)

    # ── Final Report ──────────────────────────────────────────────────
    cv2.destroyAllWindows()

    print("\n" + "="*60)
    print("OFFLINE ANALYSIS COMPLETE")
    print("="*60)
    print("Metrics and bounding box frames have been saved to the 'output/' directory.")

if __name__ == "__main__":
    main()
