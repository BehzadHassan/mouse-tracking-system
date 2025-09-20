# config.py
# Centralized configuration for reproducibility and controlled tuning across runs.
# This file is optional and not wired into the existing pipeline by default.

import numpy as np

# --- Global seeds ---
RANDOM_SEED = 1337
NP_RANDOM_SEED = 1337

def apply_seeds():
    try:
        import random
        random.seed(RANDOM_SEED)
    except Exception:
        pass
    try:
        np.random.seed(NP_RANDOM_SEED)
    except Exception:
        pass

# --- I/O defaults (not used unless imported explicitly) ---
IO = {
    "input_video": "examples/Mice4-2.mkv",
    "output_video": "output_tracked4-2.mp4",
    "output_csv": "trajectories4-2.csv",
}

# --- Detector parameters ---
DETECTOR = {
    # minimum area for connected components
    "min_area": 200,
    # use background subtractor if provided externally
    "use_bg_subtractor": False,
    # normalized detection variant toggle (only for detect_normalized)
    "use_normalized": True,
    # adaptive threshold block size and C (normalized path)
    "adaptive_block_size": 25,
    "adaptive_C": 5,
}

# --- Watershed splitting parameters ---
WATERSHED = {
    # minimum area for instances after split
    "min_area": 150,
    # distance map local max filter size
    "max_filter_size": 7,
}

# --- Descriptor / fingerprint parameters ---
DESCRIPTOR = {
    # pixel-pair distances and directions
    "distances": (1, 2, 3, 5, 7),
    "n_directions": 8,
    # histogram bins
    "n_bins": 16,
    # l2 normalization flag
    "normalize": True,
    # fingerprint comparison metric: 'bhattacharyya' or 'cosine'
    "metric": "bhattacharyya",
}

# --- Tracker parameters (baseline IDTracker) ---
TRACKER = {
    "max_age": 30,
    "min_hits": 3,
    # assignment cost threshold (combine motion+appearance)
    "descriptor_thresh": 0.7,
}

# --- Gated tracker (for future use) ---
TRACKER_GATED = {
    # IoU and velocity gating
    "min_iou_gate": 0.1,
    "max_center_speed": 100.0,  # pixels/frame
    # Exponential moving average for fingerprint updates
    "fingerprint_alpha": 0.2,  # new_fp = (1-a)*old + a*new
    # lifecycle
    "max_age": 30,
    "min_hits": 3,
    # combined cost weights
    "w_motion": 0.5,
    "w_appearance": 0.5,
    # cost acceptance threshold
    "max_cost": 0.7,
}

# --- Experiment flags ---
FLAGS = {
    # whether to compute descriptors on foreground-only pixels
    "fingerprint_on_foreground": True,
    # whether to attempt watershed splitting aggressively
    "aggressive_split": False,
    # enable trajectory drawing in staged pipeline
    "draw_trajectories": True,
} 