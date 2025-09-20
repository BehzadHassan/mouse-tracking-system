# blob.py
import numpy as np

class Blob:
    def __init__(self, bbox, score, frame_id, roi=None, mask=None):
        # bbox: (x,y,w,h)
        self.x, self.y, self.w, self.h = map(int, bbox)
        self.score = float(score)
        self.frame_id = int(frame_id)
        self.roi = roi  # grayscale crop
        self.mask = mask  # binary mask crop (same shape as roi)
        # new, optional metadata/flags for downstream modules
        self.flags = {}

    def centroid(self):
        return (self.x + self.w/2.0, self.y + self.h/2.0)

    def as_bbox(self):
        return (self.x, self.y, self.w, self.h)

    # --- Added helpers that do not affect existing usage ---
    def area(self):
        return int(self.w * self.h)

    def mask_area(self):
        if self.mask is None:
            return None
        return int(np.count_nonzero(self.mask))

    def set_flags(self, **kwargs):
        self.flags.update(kwargs)
        return self

    def get_flag(self, key, default=None):
        return self.flags.get(key, default)

    def foreground_roi(self):
        """
        Return the ROI with foreground masking applied (if mask available).
        If no mask, returns the original roi.
        """
        if self.roi is None:
            return None
        if self.mask is None:
            return self.roi
        # ensure mask is binary uint8 for multiplication
        m = (self.mask > 0).astype(self.roi.dtype)
        return (self.roi * m)
