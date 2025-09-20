#!/usr/bin/env python3
"""
Fingerprint Analysis for Mouse Tracking
======================================

This script computes per-frame fingerprints for each mouse track and generates:
1. Time series plots showing fingerprint consistency for each track
2. Distance comparison plots (within-track vs cross-track distances)
3. Analysis summary of fingerprint stability and distinctiveness
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict, deque
from tqdm import tqdm
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
import argparse
import os

from tracker_idtracker import IDTracker
from descriptor_pixelpair import compute_fingerprint, compare_fingerprints


class FingerprintAnalyzer:
    def __init__(self, video_path, output_dir="fingerprint_analysis"):
        self.video_path = video_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Data storage
        self.track_fingerprints = defaultdict(list)  # track_id -> list of fingerprints
        self.track_frames = defaultdict(list)        # track_id -> list of frame numbers
        self.track_bboxes = defaultdict(list)        # track_id -> list of bboxes
        self.frame_tracks = []                       # list of active tracks per frame
        
        # Analysis results
        self.within_track_distances = defaultdict(list)
        self.cross_track_distances = []
        self.track_stability_scores = {}
        
    def process_video(self):
        """Process the entire video and collect fingerprint data"""
        print(f"Processing video: {self.video_path}")
        
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {self.video_path}")
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Initialize tracker
        tracker = IDTracker(max_age=30, min_hits=3, descriptor_thresh=0.7)
        
        print(f"Video info: {total_frames} frames at {fps:.2f} FPS")
        
        for frame_id in tqdm(range(total_frames), desc="Processing frames"):
            ret, frame = cap.read()
            if not ret:
                break
                
            # Detect mice using the same method as main.py
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            detections = []
            for cnt in contours:
                if cv2.contourArea(cnt) < 500:  # skip noise
                    continue
                x, y, w_box, h_box = cv2.boundingRect(cnt)
                detections.append([x, y, w_box, h_box])
            
            # Update tracker
            tracks = tracker.update(detections, frame)
            
            # Store current frame's active tracks
            current_tracks = []
            for tr in tracks:
                x, y, w_box, h_box, track_id = tr
                current_tracks.append((track_id, (x, y, w_box, h_box)))
                
                # Extract ROI and compute fingerprint
                roi = frame[int(y):int(y+h_box), int(x):int(x+w_box)]
                if roi.size > 0:
                    fingerprint = compute_fingerprint(roi)
                    
                    # Store data
                    self.track_fingerprints[track_id].append(fingerprint)
                    self.track_frames[track_id].append(frame_id)
                    self.track_bboxes[track_id].append((x, y, w_box, h_box))
            
            self.frame_tracks.append(current_tracks)
            
        cap.release()
        print(f"Processed {len(self.track_fingerprints)} unique tracks")
        
    def compute_distance_analysis(self):
        """Compute within-track and cross-track distances"""
        print("Computing distance analysis...")
        
        # Compute within-track distances
        for track_id, fingerprints in self.track_fingerprints.items():
            if len(fingerprints) < 2:
                continue
                
            # Compute pairwise distances within this track
            distances = []
            for i in range(len(fingerprints)):
                for j in range(i + 1, len(fingerprints)):
                    dist = compare_fingerprints(fingerprints[i], fingerprints[j])
                    distances.append(dist)
            
            self.within_track_distances[track_id] = distances
            
            # Compute stability score (correlation with frame distance)
            if len(fingerprints) > 10:  # Need enough samples
                frame_diffs = []
                fingerprint_dists = []
                
                for i in range(len(fingerprints) - 1):
                    frame_diff = self.track_frames[track_id][i+1] - self.track_frames[track_id][i]
                    fp_dist = compare_fingerprints(fingerprints[i], fingerprints[i+1])
                    frame_diffs.append(frame_diff)
                    fingerprint_dists.append(fp_dist)
                
                if len(frame_diffs) > 5:
                    try:
                        corr, _ = pearsonr(frame_diffs, fingerprint_dists)
                        self.track_stability_scores[track_id] = abs(corr)  # Higher is more stable
                    except:
                        # Handle case where correlation cannot be computed
                        self.track_stability_scores[track_id] = 0.0
        
        # Compute cross-track distances
        all_track_ids = list(self.track_fingerprints.keys())
        for i in range(len(all_track_ids)):
            for j in range(i + 1, len(all_track_ids)):
                track1_id = all_track_ids[i]
                track2_id = all_track_ids[j]
                
                # Sample fingerprints from each track (to avoid memory issues)
                fp1_list = self.track_fingerprints[track1_id]
                fp2_list = self.track_fingerprints[track2_id]
                
                # Sample up to 20 fingerprints from each track
                n_samples = min(20, len(fp1_list), len(fp2_list))
                if n_samples < 2:
                    continue
                    
                indices1 = np.linspace(0, len(fp1_list)-1, n_samples, dtype=int)
                indices2 = np.linspace(0, len(fp2_list)-1, n_samples, dtype=int)
                
                for idx1 in indices1:
                    for idx2 in indices2:
                        dist = compare_fingerprints(fp1_list[idx1], fp2_list[idx2])
                        self.cross_track_distances.append(dist)
        
        print(f"Computed distances for {len(self.within_track_distances)} tracks")
        print(f"Cross-track distances: {len(self.cross_track_distances)}")
        
    def plot_fingerprint_time_series(self):
        """Plot fingerprint time series for each track"""
        print("Generating fingerprint time series plots...")
        
        n_tracks = len(self.track_fingerprints)
        if n_tracks == 0:
            print("No tracks found for time series analysis")
            return
            
        # Create subplots
        fig, axes = plt.subplots(n_tracks, 1, figsize=(12, 4 * n_tracks))
        if n_tracks == 1:
            axes = [axes]
            
        colors = plt.cm.tab10(np.linspace(0, 1, n_tracks))
        
        for idx, (track_id, fingerprints) in enumerate(self.track_fingerprints.items()):
            if len(fingerprints) < 2:
                continue
                
            frames = self.track_frames[track_id]
            
            # Compute fingerprint distances from first fingerprint
            distances = []
            for fp in fingerprints:
                dist = compare_fingerprints(fingerprints[0], fp)
                distances.append(dist)
            
            # Plot
            axes[idx].plot(frames, distances, 'o-', color=colors[idx], 
                          markersize=3, linewidth=1, alpha=0.7)
            axes[idx].set_title(f'Track {track_id} - Fingerprint Distance from First Frame')
            axes[idx].set_xlabel('Frame Number')
            axes[idx].set_ylabel('Bhattacharyya Distance')
            axes[idx].grid(True, alpha=0.3)
            
            # Add statistics
            mean_dist = np.mean(distances[1:])  # Exclude first frame (distance = 0)
            std_dist = np.std(distances[1:])
            axes[idx].axhline(y=mean_dist, color='red', linestyle='--', alpha=0.7, 
                            label=f'Mean: {mean_dist:.3f}±{std_dist:.3f}')
            axes[idx].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'fingerprint_time_series.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_distance_comparison(self):
        """Plot within-track vs cross-track distance distributions"""
        print("Generating distance comparison plots...")
        
        # Prepare data
        within_distances = []
        within_labels = []
        for track_id, distances in self.within_track_distances.items():
            within_distances.extend(distances)
            within_labels.extend([f'Track {track_id}'] * len(distances))
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Box plot comparison
        data_for_box = []
        labels_for_box = []
        
        # Within-track distances by track
        for track_id, distances in self.within_track_distances.items():
            if len(distances) > 0:
                data_for_box.append(distances)
                labels_for_box.append(f'Track {track_id}\n(within)')
        
        # Cross-track distances
        if len(self.cross_track_distances) > 0:
            data_for_box.append(self.cross_track_distances)
            labels_for_box.append('Cross-track\n(between)')
        
        if data_for_box:
            bp = ax1.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
            
            # Color within-track boxes differently
            for i, patch in enumerate(bp['boxes']):
                if i < len(self.within_track_distances):
                    patch.set_facecolor('lightblue')
                else:
                    patch.set_facecolor('lightcoral')
            
            ax1.set_title('Fingerprint Distance Distributions')
            ax1.set_ylabel('Bhattacharyya Distance')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(True, alpha=0.3)
        
        # Histogram comparison
        if within_distances and self.cross_track_distances:
            ax2.hist(within_distances, bins=30, alpha=0.7, label='Within-track', 
                    color='lightblue', density=True)
            ax2.hist(self.cross_track_distances, bins=30, alpha=0.7, label='Cross-track', 
                    color='lightcoral', density=True)
            ax2.set_title('Distance Distribution Comparison')
            ax2.set_xlabel('Bhattacharyya Distance')
            ax2.set_ylabel('Density')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'distance_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def plot_track_stability_heatmap(self):
        """Plot heatmap of track stability scores"""
        if not self.track_stability_scores:
            print("No stability scores available for heatmap")
            return
            
        print("Generating stability heatmap...")
        
        track_ids = list(self.track_stability_scores.keys())
        stability_scores = [self.track_stability_scores[tid] for tid in track_ids]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bar plot
        bars = ax.bar(range(len(track_ids)), stability_scores, 
                     color=plt.cm.viridis(np.array(stability_scores) / max(stability_scores)))
        
        ax.set_title('Track Fingerprint Stability Scores')
        ax.set_xlabel('Track ID')
        ax.set_ylabel('Stability Score (|correlation|)')
        ax.set_xticks(range(len(track_ids)))
        ax.set_xticklabels([f'Track {tid}' for tid in track_ids])
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, stability_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'track_stability.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
    def generate_summary_report(self):
        """Generate a summary report of the analysis"""
        print("Generating summary report...")
        
        report = []
        report.append("=" * 60)
        report.append("FINGERPRINT ANALYSIS SUMMARY")
        report.append("=" * 60)
        report.append("")
        
        # Basic statistics
        n_tracks = len(self.track_fingerprints)
        total_frames = sum(len(frames) for frames in self.track_frames.values())
        
        report.append(f"Number of tracks analyzed: {n_tracks}")
        report.append(f"Total fingerprint samples: {total_frames}")
        report.append("")
        
        # Track stability analysis
        if self.track_stability_scores:
            stability_scores = list(self.track_stability_scores.values())
            avg_stability = np.mean(stability_scores)
            std_stability = np.std(stability_scores)
            
            report.append("FINGERPRINT STABILITY ANALYSIS:")
            report.append("-" * 40)
            report.append(f"Average stability score: {avg_stability:.3f} ± {std_stability:.3f}")
            report.append(f"Stability range: {min(stability_scores):.3f} - {max(stability_scores):.3f}")
            report.append("")
            
            # Individual track stability
            for track_id, score in self.track_stability_scores.items():
                stability_level = "High" if score > 0.7 else "Medium" if score > 0.4 else "Low"
                report.append(f"Track {track_id}: {score:.3f} ({stability_level})")
            report.append("")
        
        # Distance analysis
        if self.within_track_distances and self.cross_track_distances:
            within_means = [np.mean(dists) for dists in self.within_track_distances.values() if dists]
            cross_mean = np.mean(self.cross_track_distances)
            
            report.append("DISTANCE ANALYSIS:")
            report.append("-" * 40)
            report.append(f"Average within-track distance: {np.mean(within_means):.3f}")
            report.append(f"Average cross-track distance: {cross_mean:.3f}")
            report.append(f"Separation ratio: {cross_mean / np.mean(within_means):.2f}x")
            report.append("")
            
            # Separation analysis
            if cross_mean > np.mean(within_means) * 1.5:
                separation_quality = "EXCELLENT"
            elif cross_mean > np.mean(within_means) * 1.2:
                separation_quality = "GOOD"
            elif cross_mean > np.mean(within_means):
                separation_quality = "FAIR"
            else:
                separation_quality = "POOR"
                
            report.append(f"Fingerprint distinctiveness: {separation_quality}")
            report.append("")
        
        # Overall assessment
        report.append("OVERALL ASSESSMENT:")
        report.append("-" * 40)
        
        if self.track_stability_scores:
            avg_stability = np.mean(list(self.track_stability_scores.values()))
            if avg_stability > 0.6:
                stability_assessment = "STABLE - Fingerprints remain consistent over time"
            elif avg_stability > 0.3:
                stability_assessment = "MODERATELY STABLE - Some variation in fingerprints"
            else:
                stability_assessment = "UNSTABLE - High variation in fingerprints over time"
        else:
            stability_assessment = "INSUFFICIENT DATA - Cannot assess stability"
            
        report.append(f"Fingerprint stability: {stability_assessment}")
        
        if self.within_track_distances and self.cross_track_distances:
            within_avg = np.mean([np.mean(dists) for dists in self.within_track_distances.values() if dists])
            cross_avg = np.mean(self.cross_track_distances)
            
            if cross_avg > within_avg * 1.5:
                distinctiveness_assessment = "HIGHLY DISTINCT - Clear separation between different mice"
            elif cross_avg > within_avg * 1.2:
                distinctiveness_assessment = "DISTINCT - Good separation between different mice"
            elif cross_avg > within_avg:
                distinctiveness_assessment = "SOMEWHAT DISTINCT - Some separation between different mice"
            else:
                distinctiveness_assessment = "NOT DISTINCT - Poor separation between different mice"
        else:
            distinctiveness_assessment = "INSUFFICIENT DATA - Cannot assess distinctiveness"
            
        report.append(f"Fingerprint distinctiveness: {distinctiveness_assessment}")
        report.append("")
        report.append("=" * 60)
        
        # Save report
        report_text = "\n".join(report)
        with open(os.path.join(self.output_dir, 'analysis_summary.txt'), 'w') as f:
            f.write(report_text)
        
        print(report_text)
        
    def run_analysis(self):
        """Run the complete fingerprint analysis"""
        print("Starting fingerprint analysis...")
        
        # Process video
        self.process_video()
        
        # Compute distances
        self.compute_distance_analysis()
        
        # Generate plots
        self.plot_fingerprint_time_series()
        self.plot_distance_comparison()
        self.plot_track_stability_heatmap()
        
        # Generate summary
        self.generate_summary_report()
        
        print(f"\nAnalysis complete! Results saved to: {self.output_dir}")
        print("Generated files:")
        print("- fingerprint_time_series.png")
        print("- distance_comparison.png") 
        print("- track_stability.png")
        print("- analysis_summary.txt")


def main():
    parser = argparse.ArgumentParser(description='Analyze mouse tracking fingerprints')
    parser.add_argument('--video', default='Mice4-2.mkv', 
                       help='Path to input video file')
    parser.add_argument('--output', default='fingerprint_analysis',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    analyzer = FingerprintAnalyzer(args.video, args.output)
    analyzer.run_analysis()


if __name__ == "__main__":
    main()
