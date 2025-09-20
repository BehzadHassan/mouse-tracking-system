#!/usr/bin/env python3
"""
Robust Fingerprinting System for Mouse Tracking
==============================================

This module implements a more robust fingerprinting system that is less sensitive
to lighting changes, pose variations, and other environmental factors.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cosine
import warnings

def normalize_roi(roi, target_size=(64, 64)):
    """
    Normalize ROI to standard size and apply preprocessing for robustness
    """
    if roi is None or roi.size == 0:
        return np.zeros(target_size, dtype=np.uint8)
    
    # Convert to grayscale if needed
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi.copy()
    
    # Resize to target size
    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    
    # Apply histogram equalization for lighting invariance
    equalized = cv2.equalizeHist(resized)
    
    return equalized

def compute_robust_descriptor(roi, target_size=(64, 64)):
    """
    Compute a robust descriptor that combines multiple invariant features
    """
    if roi is None or roi.size == 0:
        return np.zeros(256, dtype=np.float32)
    
    # Normalize ROI
    normalized = normalize_roi(roi, target_size)
    
    # 1. Local Binary Pattern (LBP) - rotation and lighting invariant
    lbp = compute_lbp(normalized)
    
    # 2. Histogram of Oriented Gradients (HOG) - shape descriptor
    hog = compute_hog(normalized)
    
    # 3. Texture features using Gabor filters
    gabor = compute_gabor_features(normalized)
    
    # 4. Color moments (if color available)
    moments = compute_color_moments(normalized)
    
    # Combine all features
    descriptor = np.concatenate([lbp, hog, gabor, moments]).astype(np.float32)
    
    # Normalize to unit length
    norm = np.linalg.norm(descriptor)
    if norm > 0:
        descriptor = descriptor / norm
    
    return descriptor

def compute_lbp(image, radius=2, n_points=8):
    """
    Compute Local Binary Pattern histogram
    """
    # Simple LBP implementation
    rows, cols = image.shape
    lbp = np.zeros_like(image)
    
    for i in range(radius, rows - radius):
        for j in range(radius, cols - radius):
            center = image[i, j]
            binary_string = ""
            for k in range(n_points):
                angle = 2 * np.pi * k / n_points
                x = int(i + radius * np.cos(angle))
                y = int(j + radius * np.sin(angle))
                if x < rows and y < cols:
                    binary_string += "1" if image[x, y] >= center else "0"
            
            # Convert binary to decimal
            lbp[i, j] = int(binary_string, 2)
    
    # Compute histogram
    hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
    return hist.astype(np.float32) / (hist.sum() + 1e-8)

def compute_hog(image, cell_size=(8, 8), block_size=(2, 2), nbins=9):
    """
    Compute Histogram of Oriented Gradients
    """
    # Compute gradients
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    
    # Compute magnitude and orientation
    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx) * 180 / np.pi
    orientation = (orientation + 360) % 360  # Convert to 0-360
    
    # Compute HOG
    rows, cols = image.shape
    cell_rows = rows // cell_size[0]
    cell_cols = cols // cell_size[1]
    
    hog_features = []
    
    for i in range(cell_rows):
        for j in range(cell_cols):
            # Extract cell
            y1 = i * cell_size[0]
            y2 = min((i + 1) * cell_size[0], rows)
            x1 = j * cell_size[1]
            x2 = min((j + 1) * cell_size[1], cols)
            
            cell_mag = magnitude[y1:y2, x1:x2]
            cell_ori = orientation[y1:y2, x1:x2]
            
            # Compute histogram for this cell
            hist, _ = np.histogram(cell_ori.ravel(), bins=nbins, 
                                 range=(0, 360), weights=cell_mag.ravel())
            hog_features.extend(hist)
    
    return np.array(hog_features, dtype=np.float32)

def compute_gabor_features(image, frequencies=[0.1, 0.2, 0.3], orientations=[0, 45, 90, 135]):
    """
    Compute Gabor filter responses for texture analysis
    """
    features = []
    
    for freq in frequencies:
        for angle in orientations:
            # Create Gabor kernel
            kernel = cv2.getGaborKernel((21, 21), 5, np.radians(angle), 
                                      2*np.pi*freq, 0.5, 0, ktype=cv2.CV_32F)
            
            # Apply filter
            filtered = cv2.filter2D(image, cv2.CV_32F, kernel)
            
            # Compute statistics
            features.extend([
                np.mean(filtered),
                np.std(filtered),
                np.var(filtered)
            ])
    
    return np.array(features, dtype=np.float32)

def compute_color_moments(image):
    """
    Compute color moments (mean, std, skewness) for grayscale image
    """
    # For grayscale, compute moments
    mean_val = np.mean(image)
    std_val = np.std(image)
    
    # Skewness
    skewness = np.mean(((image - mean_val) / (std_val + 1e-8)) ** 3)
    
    return np.array([mean_val, std_val, skewness], dtype=np.float32)

def compute_stability_metric(fingerprints):
    """
    Compute a better stability metric based on variance and consistency
    """
    if len(fingerprints) < 3:
        return 0.0
    
    # Compute pairwise distances
    distances = []
    for i in range(len(fingerprints)):
        for j in range(i + 1, len(fingerprints)):
            dist = compare_robust_fingerprints(fingerprints[i], fingerprints[j])
            distances.append(dist)
    
    if not distances:
        return 0.0
    
    # Stability is inverse of variance (lower variance = higher stability)
    variance = np.var(distances)
    mean_dist = np.mean(distances)
    
    # Normalize stability score (0-1, higher is better)
    stability = 1.0 / (1.0 + variance)
    
    return min(stability, 1.0)

def compare_robust_fingerprints(fp1, fp2):
    """
    Compare two robust fingerprints using cosine distance
    """
    if fp1 is None or fp2 is None:
        return 1.0
    
    fp1 = np.asarray(fp1, dtype=np.float32)
    fp2 = np.asarray(fp2, dtype=np.float32)
    
    if len(fp1) != len(fp2):
        return 1.0
    
    # Use cosine distance
    return cosine(fp1, fp2)

def compute_enhanced_fingerprint(roi, mask=None):
    """
    Main function to compute enhanced fingerprint
    """
    if roi is None or roi.size == 0:
        return np.zeros(256, dtype=np.float32)
    
    # Apply mask if provided
    if mask is not None and mask.size == roi.size:
        if roi.ndim == 3:
            roi_masked = roi.copy()
            for c in range(roi.shape[2]):
                roi_masked[:, :, c] = roi[:, :, c] * (mask > 0).astype(roi.dtype)
            roi = roi_masked
        else:
            roi = roi * (mask > 0).astype(roi.dtype)
    
    return compute_robust_descriptor(roi)

# Backward compatibility
def compute_fingerprint(roi, mask=None, **kwargs):
    """
    Wrapper for backward compatibility
    """
    return compute_enhanced_fingerprint(roi, mask)

def compare_fingerprints(fp1, fp2, metric="cosine"):
    """
    Wrapper for backward compatibility
    """
    return compare_robust_fingerprints(fp1, fp2)
