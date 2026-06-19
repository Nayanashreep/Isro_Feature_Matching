import cv2
import numpy as np

def is_plausible_terrain(patch_bgr: np.ndarray,
                         hue_min: int = 5,
                         hue_max: int = 25,
                         sat_min: float = 30.0,
                         glare_max_frac: float = 0.15) -> tuple[bool, str]:
    """
    Returns (is_plausible, reason).
    Hue range tuned to red laterite soil (OpenCV 0-179 scale).
    """
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    mean_hue = float(h.mean())
    mean_sat = float(s.mean())
    glare_frac = float(np.mean(v > 240))

    if not (hue_min <= mean_hue <= hue_max):
        return False, "hue_out_of_range"
    if mean_sat < sat_min:
        return False, "too_flat_low_saturation"
    if glare_frac > glare_max_frac:
        return False, "glare_overexposed"

    return True, "ok"