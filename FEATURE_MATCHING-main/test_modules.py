import cv2
import numpy as np
from terrain_gate import is_plausible_terrain
from multiscale_ncc import multiscale_ncc
from main_feature_extraction import is_suspiciously_close_to_existing

def test_terrain_gate():
    print("Running test_terrain_gate...")
    
    # 1. Plausible terrain patch (Hue 15, Sat 100, Val 150)
    hsv_patch = np.zeros((128, 128, 3), dtype=np.uint8)
    hsv_patch[:, :] = [15, 100, 150]
    bgr_patch = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)
    passed, reason = is_plausible_terrain(bgr_patch, hue_min=5, hue_max=25, sat_min=30.0, glare_max_frac=0.15)
    assert passed is True, f"Failed plausible test: {reason}"
    
    # 2. Out of range hue (Hue 50, Sat 100, Val 150)
    hsv_patch[:, :] = [50, 100, 150]
    bgr_patch = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)
    passed, reason = is_plausible_terrain(bgr_patch, hue_min=5, hue_max=25, sat_min=30.0, glare_max_frac=0.15)
    assert passed is False and reason == "hue_out_of_range", f"Failed hue gate: {passed}, {reason}"
    
    # 3. Too flat saturation (Hue 15, Sat 10, Val 150)
    hsv_patch[:, :] = [15, 10, 150]
    bgr_patch = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)
    passed, reason = is_plausible_terrain(bgr_patch, hue_min=5, hue_max=25, sat_min=30.0, glare_max_frac=0.15)
    assert passed is False and reason == "too_flat_low_saturation", f"Failed saturation gate: {passed}, {reason}"
    
    # 4. Glare overexposed (Hue 15, Sat 100, Val 245)
    hsv_patch[:, :] = [15, 100, 245]
    bgr_patch = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)
    passed, reason = is_plausible_terrain(bgr_patch, hue_min=5, hue_max=25, sat_min=30.0, glare_max_frac=0.15)
    assert passed is False and reason == "glare_overexposed", f"Failed glare gate: {passed}, {reason}"
    
    print("test_terrain_gate PASSED")

def test_multiscale_ncc():
    print("Running test_multiscale_ncc...")
    
    # Create matching reference (128x128) and query patch
    ref = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(ref, (64, 64), 30, 255, -1)
    
    # Patch is identical to ref (but BGR)
    patch_bgr = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
    res = multiscale_ncc(ref, patch_bgr)
    
    assert res["score_128"] > 0.9, f"Failed score_128: {res}"
    assert res["score_256"] > 0.9, f"Failed score_256: {res}"
    assert res["combined"] > 0.9, f"Failed combined: {res}"
    
    # Create mismatched query patch
    mismatched_ref = np.zeros((128, 128), dtype=np.uint8)
    cv2.rectangle(mismatched_ref, (20, 20), (100, 100), 255, -1)
    mismatched_patch_bgr = cv2.cvtColor(mismatched_ref, cv2.COLOR_GRAY2BGR)
    res_mismatch = multiscale_ncc(ref, mismatched_patch_bgr)
    
    assert res_mismatch["combined"] < 0.7, f"Mismatch score should be low: {res_mismatch}"
    
    print("test_multiscale_ncc PASSED")

def test_suspicious_overlap():
    print("Running test_suspicious_overlap...")
    
    confirmed = {
        "seed_a": {"pixel_x": 100, "pixel_y": 100, "frame_id": 1},
        "seed_b": {"pixel_x": 300, "pixel_y": 300, "frame_id": 2}
    }
    
    # 1. Suspiciously close (100px away from seed_a)
    assert is_suspiciously_close_to_existing(150, 100, confirmed, min_distance_px=128) is True
    
    # 2. Far away (150px away from both seed_a and seed_b)
    assert is_suspiciously_close_to_existing(100, 250, confirmed, min_distance_px=128) is False
    
    print("test_suspicious_overlap PASSED")

if __name__ == "__main__":
    test_terrain_gate()
    test_multiscale_ncc()
    test_suspicious_overlap()
    print("All unit tests PASSED successfully!")
