# Monocular Range Estimation

A real-time object detection and depth estimation system that combines YOLOv5 for object detection with MiDaS for depth estimation. It estimates the relative distance to detected objects from a single camera, with no depth sensor.

> **Author:** Kevin Mastascusa  
> **Last Updated:** June 15, 2024 9:54 PM

## Project Evolution

The project began as a geometric-based distance estimation system using focal length calculations, where:
- Distance was calculated using the relationship between object size, focal length, and image plane
- Basic computer vision techniques were used for object detection
- Simple geometric approximations were employed for depth estimation

It now:
- Uses deep learning for both object detection (YOLOv5n) and depth estimation (MiDaS small)
- Reads relative depth from a MiDaS depth map instead of relying on a known object width
- Runs both models through ONNX Runtime on live webcam frames

## Features

- Real-time object detection using YOLOv5
- Relative depth estimation using MiDaS
- Combined visualization of object detection and depth map
- Relative distance estimate for each detected object
- Support for webcam input
- Both models run through ONNX Runtime

## Requirements

- Python 3.8+
- OpenCV
- PyTorch
- ONNX Runtime
- Other dependencies listed in `requirements.txt`

## Installation

1. Clone the repository:
```bash
git clone https://github.com/kevinmastascusa/monocular-range-estimation.git
cd monocular-range-estimation
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows, use: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download required models:
```bash
python download_models.py
```

## Usage

Run the main script to start object detection and depth estimation:
```bash
python ocular_core/distance_aware_object_detection.py
```

### Controls
- Press 'q' to quit the application
- The application will show two windows:
  - Object Detection: Shows the video feed with bounding boxes and distance estimates
  - Depth Map: Shows the depth estimation visualization

## Project Structure

```
monocular-range-estimation/
├── ocular_core/
│   └── distance_aware_object_detection.py  # Main application code
├── models/                                 # Downloaded model files
├── requirements.txt                        # Python dependencies
├── download_models.py                      # Model download script
└── README.md                              # This file
```

## How It Works

1. **Object Detection**
   - Uses YOLOv5 to detect objects in the video stream
   - Processes frames in real-time
   - Applies a 0.45 confidence threshold

2. **Depth Estimation**
   - Uses MiDaS to estimate depth for each frame
   - Generates a relative depth map for each frame

3. **Distance Calculation**
   - Combines detection and depth information
   - Estimates relative distances to objects
   - Provides real-time distance updates

4. **Visualization**
   - Displays bounding boxes with distance estimates
   - Shows depth map with color-coded distances
   - Updates in real-time

## Model Information

### YOLOv5
- **Model**: YOLOv5n (nano version)
- **Input Size**: 640x640
- **Confidence Threshold**: 0.45
- **Runtime**: ONNX Runtime

### MiDaS
- **Model**: MiDaS small v3
- **Input Size**: 384x384
- **Output**: Relative depth map

## Contributing

We welcome contributions! Please feel free to:
- Submit issues and enhancement requests
- Fork the repository and create pull requests
- Improve documentation
- Add new features

## License

All rights reserved. This repository has no open-source license.

## Acknowledgments

- The Ultralytics YOLOv5 team for the object detection model
- The Intel ISL MiDaS team for the depth estimation model
- OpenCV community for the computer vision tools
