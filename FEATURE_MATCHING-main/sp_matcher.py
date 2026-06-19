import cv2
import numpy as np

torch = None
_extractor = None
_matcher   = None
_device    = None
_mode      = "SIFT" # or "SP"

def _init_models():
    global _extractor, _matcher, _device, _mode, torch
    if _extractor is not None:
        return
        
    try:
        import torch
        from lightglue import LightGlue, SuperPoint
        _device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _extractor = SuperPoint(max_num_keypoints=2048).eval().to(_device)
        _matcher   = LightGlue(features="superpoint").eval().to(_device)
        _mode = "SP"
        print(f"[MATCHER] Loaded SuperPoint+LightGlue on {_device}")
    except ImportError:
        _mode = "SIFT"
        _extractor = cv2.SIFT_create(nfeatures=2000)
        
        # FLANN parameters for SIFT
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        _matcher = cv2.FlannBasedMatcher(index_params, search_params)
        print("[MATCHER] lightglue not installed — Falling back to SIFT+FLANN")

def extract_features(img_bgr: np.ndarray):
    """
    Extract features from an image. 
    Can be used on both 128x128 seeds and 720p HD frames.
    """
    _init_models()
    
    if _mode == "SP":
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        t = t.unsqueeze(0).to(_device)
        with torch.no_grad():
            feats = _extractor({"image": t})
        return feats
    else:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, descs = _extractor.detectAndCompute(gray, None)
        return {"kps": kps, "descs": descs}

def match_features(feats0, feats1):
    """
    Match two sets of features.
    """
    if _mode == "SP":
        with torch.no_grad():
            matches_dict = _matcher({"image0": feats0, "image1": feats1})
            matches_raw = matches_dict["matches"]
            if isinstance(matches_raw, list) or isinstance(matches_raw, tuple):
                matches = matches_raw[0].cpu().numpy()
            else:
                matches = matches_raw.cpu().numpy()
            
            if len(matches) < 4:
                return None, None
                
            kp0 = feats0["keypoints"][0].cpu().numpy()[matches[:, 0]]
            kp1 = feats1["keypoints"][0].cpu().numpy()[matches[:, 1]]
            return kp0, kp1
    else:
        descs0 = feats0["descs"]
        descs1 = feats1["descs"]
        
        if descs0 is None or descs1 is None or len(descs0) < 2 or len(descs1) < 2:
            return None, None
            
        matches = _matcher.knnMatch(descs0, descs1, k=2)
        
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
                    
        if len(good_matches) < 4:
            return None, None
            
        kp0 = np.float32([feats0["kps"][m.queryIdx].pt for m in good_matches])
        kp1 = np.float32([feats1["kps"][m.trainIdx].pt for m in good_matches])
        return kp0, kp1

def find_target_homography(seed_feats, frame_feats, seed_shape, min_inliers=15):
    """
    Matches features and finds the homography polygon in the frame.
    Returns (center_x, center_y, polygon, inlier_count).
    If match fails or inliers < min_inliers, returns (None, None, None, inliers).
    """
    kp0, kp1 = match_features(seed_feats, frame_feats)
    
    if kp0 is None or len(kp0) < 4:
        return None, None, None, 0
        
    H, mask = cv2.findHomography(kp0, kp1, cv2.USAC_MAGSAC, 5.0)
    
    if H is None or mask is None:
        return None, None, None, 0
        
    inliers = int(mask.sum())
    if inliers < min_inliers:
        return None, None, None, inliers
        
    # Transform the 128x128 seed corners into the frame
    h, w = seed_shape[:2]
    corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    
    try:
        dst = cv2.perspectiveTransform(corners, H)
    except cv2.error:
        return None, None, None, inliers
    
    # Calculate center
    M = cv2.moments(dst)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return cx, cy, np.int32(dst), inliers
        
    return None, None, None, inliers
