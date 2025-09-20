# Installation and Setup Guide

## Quick Installation

### 1. Prerequisites
Ensure you have Python 3.7+ installed on your system.

### 2. Install Dependencies
```bash
pip install opencv-python numpy matplotlib scipy tqdm seaborn pandas
```

### 3. Download Project
Extract the project files to your desired directory.

### 4. Test Installation
```bash
cd Mouse_Tracking_Project_Submission
python src/main.py
```

## Detailed Setup

### Option 1: Using pip (Recommended)
```bash
# Create virtual environment (optional but recommended)
python -m venv mouse_tracking_env
source mouse_tracking_env/bin/activate  # On Windows: mouse_tracking_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python src/main.py
```

### Option 2: Using conda
```bash
# Create conda environment
conda create -n mouse_tracking python=3.8
conda activate mouse_tracking

# Install packages
conda install opencv numpy matplotlib scipy
pip install tqdm seaborn pandas

# Run the application
python src/main.py
```

## Configuration

### 1. Basic Configuration
Edit `src/config.py` to set your preferences:

```python
# Input/Output settings
IO = {
    "input_video": "examples/Mice4-2.mkv",
    "output_video": "output_tracked.mp4",
    "output_csv": "trajectories.csv"
}

# Tracking parameters
TRACKER_CONFIG = {
    "max_age": 30,              # Keep lost tracks for 30 frames
    "min_hits": 3,              # Confirm track after 3 hits
    "descriptor_thresh": 0.7    # Fingerprint matching threshold
}
```

### 2. Advanced Configuration
For custom analysis, modify the analysis scripts:

```python
# In enhanced_fingerprint_analysis.py
analyzer = EnhancedFingerprintAnalyzer(
    video_path="your_video.mp4",
    output_dir="custom_results"
)
```

## Usage Examples

### 1. Basic Tracking
```bash
# Run tracking on default video
python src/main.py

# Run on custom video
python src/main.py --input your_video.mp4 --output results.mp4
```

### 2. Fingerprint Analysis
```bash
# Run enhanced analysis
python src/enhanced_fingerprint_analysis.py --video examples/Mice4-2.mkv --output results/

# Run original analysis for comparison
python src/fingerprint_analysis_fixed.py --video examples/Mice4-2.mkv --output results/
```

### 3. Custom Analysis
```python
from src.robust_fingerprint import compute_enhanced_fingerprint
from src.tracker_idtracker import IDTracker

# Use in your own code
tracker = IDTracker()
fingerprint = compute_enhanced_fingerprint(roi)
```

## Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# If you get import errors, ensure all dependencies are installed
pip install --upgrade opencv-python numpy matplotlib scipy tqdm seaborn pandas
```

#### 2. Video Codec Issues
```bash
# Install additional codecs
pip install opencv-python-headless
# Or use ffmpeg for video processing
```

#### 3. Memory Issues
```python
# Reduce video resolution or use sampling
# Edit config.py to add memory optimization
MEMORY_CONFIG = {
    "max_tracks": 10,
    "sample_frames": 0.5  # Process every other frame
}
```

#### 4. Display Issues (Linux)
```bash
# For headless systems, ensure matplotlib uses Agg backend
export MPLBACKEND=Agg
python src/enhanced_fingerprint_analysis.py
```

### Performance Optimization

#### 1. For Large Videos
```python
# Process in chunks
chunk_size = 1000  # frames
for start_frame in range(0, total_frames, chunk_size):
    process_chunk(start_frame, min(start_frame + chunk_size, total_frames))
```

#### 2. For Real-time Processing
```python
# Reduce analysis complexity
FINGERPRINT_CONFIG = {
    "target_size": (32, 32),  # Smaller ROI
    "simplified_features": True  # Use fewer descriptors
}
```

## System Requirements

### Minimum Requirements
- **OS**: Windows 7+, macOS 10.12+, Ubuntu 16.04+
- **Python**: 3.7+
- **RAM**: 4GB
- **Storage**: 2GB free space
- **CPU**: Dual-core 2.0GHz

### Recommended Requirements
- **OS**: Windows 10+, macOS 10.15+, Ubuntu 18.04+
- **Python**: 3.8+
- **RAM**: 8GB+
- **Storage**: 5GB+ free space
- **CPU**: Quad-core 3.0GHz+

### GPU Acceleration (Optional)
```bash
# For CUDA support (if available)
pip install opencv-python-gpu
# Or for OpenCL support
pip install opencv-contrib-python
```

## Testing

### 1. Run Test Suite
```bash
# Test basic functionality
python -c "import src.tracker_idtracker; print('Tracking module OK')"
python -c "import src.robust_fingerprint; print('Fingerprinting module OK')"

# Test analysis
python src/enhanced_fingerprint_analysis.py --video examples/Mice4-2.mkv --output test_results/
```

### 2. Verify Results
Check that the following files are generated:
- `test_results/enhanced_fingerprint_time_series.png`
- `test_results/enhanced_distance_comparison.png`
- `test_results/enhanced_track_stability.png`
- `test_results/enhanced_analysis_summary.txt`

## Support

### Getting Help
1. Check the troubleshooting section above
2. Review the technical specifications
3. Examine the example code in `src/`
4. Check the analysis results for insights

### Reporting Issues
When reporting issues, please include:
- Operating system and Python version
- Error messages and stack traces
- Input video specifications
- Configuration settings used

### Performance Issues
For performance problems, provide:
- System specifications
- Video file details (resolution, frame rate, duration)
- Processing time measurements
- Memory usage statistics
