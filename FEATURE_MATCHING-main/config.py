# ── IRoC Perception V2 Config ──────────────────────────────────────
FRAME_W, FRAME_H   = 1280, 720
PATCH_SIZE         = 128
STRIDE             = 64          # 50% overlap → ~130 patches/frame
NCC_THRESHOLD      = 0.55        # minimum NCC score to consider a match (lowered to catch imperfect rotations/scales)
USE_SP             = False       # disable SP verification entirely for now
SP_INLIER_MIN      = 3           # minimum SP inliers to confirm
HEATMAP_DECAY      = 0.85        # older frames contribute less
HEATMAP_FRAMES     = 8           # accumulate over N frames
CONFIRM_PEAK       = 0.75        # heatmap peak to declare found
BLUR_MIN           = 20.0        # skip patch if Laplacian var < this
TEXTURE_MIN        = 15.0        # skip patch if texture variance is too low (lowered to allow slightly blurry patches)
REF_DIR            = "references"
CAMERA_FOV_H_DEG   = 102         # Pi Camera Module 3 Wide (Horizontal)
CAMERA_FOV_V_DEG   = 67          # Pi Camera Module 3 Wide (Vertical)
ALTITUDE_M         = 4.0         # assumed hover altitude for coord math
PHASH_HAMMING_THRESHOLD  = 8     # frames with hamming < this are candidates
PIXEL_DIFF_THRESHOLD     = 3.0   # mean abs pixel diff below this = duplicate
PROCESSED_LOG_PATH       = "processed_log.json"
# Terrain Gate (PLACEHOLDER VALUES)
# Must be calibrated using actual competition arena images

#These exact threshold values are placeholders. We will calibrate them from a real arena photo before competition — flag this clearly in code
#comments so we remember to update them.
TERRAIN_HUE_MIN = 5
TERRAIN_HUE_MAX = 25
TERRAIN_SAT_MIN = 30.0
TERRAIN_GLARE_MAX = 0.15

NCC_UPSAMPLE_SIZE = 256

