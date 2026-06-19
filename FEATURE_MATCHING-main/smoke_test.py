import cv2
import numpy as np
from main_feature_extraction import extract_patches
from heatmap import get_grid_shape
from config import FRAME_W, FRAME_H, PATCH_SIZE, STRIDE

def run_smoke_test():
    print(f"Frame Size: {FRAME_W}x{FRAME_H}")
    print(f"Patch Size: {PATCH_SIZE}, Stride: {STRIDE}")
    
    # Create a dummy image
    dummy_frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    
    patches = extract_patches(dummy_frame, PATCH_SIZE, STRIDE)
    print(f"Extracted {len(patches)} patches.")
    
    expected_rows, expected_cols = get_grid_shape(FRAME_H, FRAME_W, PATCH_SIZE, STRIDE)
    expected_total = expected_rows * expected_cols
    print(f"Expected patches from get_grid_shape: {expected_rows}x{expected_cols} = {expected_total}")
    
    if len(patches) == expected_total:
        print("SUCCESS: Patch count matches expected grid shape.")
    else:
        print("ERROR: Patch count mismatch!")

if __name__ == "__main__":
    run_smoke_test()
