import numpy as np

class SpatialTracker:
    """
    Tracks target detections over consecutive frames to confirm presence
    and reject false positives. Replaces the old grid-based Heatmap.
    """
    def __init__(self, history_size=5, min_confirm=3, max_dist=50.0):
        self.history_size = history_size
        self.min_confirm = min_confirm
        self.max_dist = max_dist
        
        # History format: [(frame_id, x, y), ...]
        self.history = []
        self.confirmed = False

    def update(self, frame_id: int, px: int, py: int) -> bool:
        """
        Records a detection and checks if temporal confirmation is met.
        """
        self.history.append((frame_id, px, py))
        
        # Keep only the last 'history_size' elements
        if len(self.history) > self.history_size:
            self.history.pop(0)
            
        # Check if we have enough detections in the recent history
        # that are spatially close to the current detection.
        close_count = 0
        for (_, hx, hy) in self.history:
            dist = np.hypot(hx - px, hy - py)
            if dist <= self.max_dist:
                close_count += 1
                
        if close_count >= self.min_confirm:
            self.confirmed = True
            return True
            
        return False
        
    def reset(self):
        self.history.clear()
        self.confirmed = False

def get_grid_shape(frame_h: int, frame_w: int, patch_size: int, stride: int) -> tuple[int, int]:
    rows = (frame_h - patch_size) // stride + 1
    cols = (frame_w - patch_size) // stride + 1
    return rows, cols

