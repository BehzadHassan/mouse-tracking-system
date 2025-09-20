#!/usr/bin/env python3
"""
Tests for the robust fingerprinting system
"""

import unittest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from robust_fingerprint import compute_robust_descriptor, normalize_roi

class TestRobustFingerprint(unittest.TestCase):
    """Test cases for robust fingerprinting functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_roi = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        self.empty_roi = np.array([])
        self.none_roi = None
    
    def test_normalize_roi_valid_input(self):
        """Test ROI normalization with valid input"""
        normalized = normalize_roi(self.test_roi)
        self.assertEqual(normalized.shape, (64, 64))
        self.assertEqual(normalized.dtype, np.uint8)
    
    def test_normalize_roi_empty_input(self):
        """Test ROI normalization with empty input"""
        normalized = normalize_roi(self.empty_roi)
        self.assertEqual(normalized.shape, (64, 64))
        self.assertEqual(normalized.dtype, np.uint8)
    
    def test_normalize_roi_none_input(self):
        """Test ROI normalization with None input"""
        normalized = normalize_roi(self.none_roi)
        self.assertEqual(normalized.shape, (64, 64))
        self.assertEqual(normalized.dtype, np.uint8)
    
    def test_compute_robust_descriptor_valid_input(self):
        """Test robust descriptor computation with valid input"""
        descriptor = compute_robust_descriptor(self.test_roi)
        self.assertIsInstance(descriptor, np.ndarray)
        self.assertEqual(len(descriptor), 256)
        self.assertEqual(descriptor.dtype, np.float32)
    
    def test_compute_robust_descriptor_empty_input(self):
        """Test robust descriptor computation with empty input"""
        descriptor = compute_robust_descriptor(self.empty_roi)
        self.assertIsInstance(descriptor, np.ndarray)
        self.assertEqual(len(descriptor), 256)
        self.assertEqual(descriptor.dtype, np.float32)
    
    def test_compute_robust_descriptor_none_input(self):
        """Test robust descriptor computation with None input"""
        descriptor = compute_robust_descriptor(self.none_roi)
        self.assertIsInstance(descriptor, np.ndarray)
        self.assertEqual(len(descriptor), 256)
        self.assertEqual(descriptor.dtype, np.float32)
    
    def test_descriptor_consistency(self):
        """Test that descriptors are consistent for the same input"""
        desc1 = compute_robust_descriptor(self.test_roi)
        desc2 = compute_robust_descriptor(self.test_roi)
        np.testing.assert_array_almost_equal(desc1, desc2, decimal=5)
    
    def test_descriptor_different_inputs(self):
        """Test that different inputs produce different descriptors"""
        roi1 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        roi2 = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        
        desc1 = compute_robust_descriptor(roi1)
        desc2 = compute_robust_descriptor(roi2)
        
        # Descriptors should be different for different inputs
        self.assertFalse(np.allclose(desc1, desc2, atol=1e-6))

if __name__ == '__main__':
    unittest.main()
