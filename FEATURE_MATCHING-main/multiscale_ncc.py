import cv2
import numpy as np

def ncc_score(ref_gray: np.ndarray, query_gray: np.ndarray) -> float:
    if ref_gray.shape != query_gray.shape:
        query_gray = cv2.resize(query_gray, (ref_gray.shape[1], ref_gray.shape[0]))
    result = cv2.matchTemplate(
        query_gray.astype(np.float32),
        ref_gray.astype(np.float32),
        cv2.TM_CCOEFF_NORMED
    )
    return float(result[0, 0])


def multiscale_ncc(ref_gray_128: np.ndarray,
                   patch_full_res_bgr: np.ndarray) -> dict:
    """
    Computes NCC at native 128x128 and at upsampled 256x256.
    Returns dict with both scores and the conservative (min) combined score.
    Use the combined score for thresholding — it only stays high if
    BOTH resolutions agree the patch matches.
    """
    patch_gray = cv2.cvtColor(patch_full_res_bgr, cv2.COLOR_BGR2GRAY)

    # Native scale (existing behaviour)
    patch_128 = cv2.resize(patch_gray, (128, 128))
    score_low = ncc_score(ref_gray_128, patch_128)

    # Upsampled scale — recovers fine texture lost at 128x128
    ref_256   = cv2.resize(ref_gray_128, (256, 256), interpolation=cv2.INTER_CUBIC)
    patch_256 = cv2.resize(patch_gray, (256, 256))
    score_high = ncc_score(ref_256, patch_256)

    return {
        "score_128": round(score_low, 4),
        "score_256": round(score_high, 4),
        "combined":  round(min(score_low, score_high), 4),
    }
