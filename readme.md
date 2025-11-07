# Real-Time Video Filtering and Enhancement Application

A comprehensive real-time video processing application built with OpenCV that captures live camera input and applies various computer vision filters and effects.

![Project Demo](https://img.shields.io/badge/OpenCV-4.x-blue)
![C++](https://img.shields.io/badge/C++-11-green)
![License](https://img.shields.io/badge/license-MIT-orange)

## 📋 Table of Contents
- [Features](#features)
- [Demo](#demo)
- [Installation](#installation)
- [Usage](#usage)
- [Keyboard Controls](#keyboard-controls)
- [Technical Details](#technical-details)
- [Project Structure](#project-structure)
- [Performance](#performance)
- [Future Enhancements](#future-enhancements)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## ✨ Features

### Core Filters & Effects
- **Grayscale Conversion** - Standard OpenCV implementation using perceptual color weights (Y = 0.114B + 0.587G + 0.299R)
- **Custom Grayscale** - Alternative grayscale using inverted red channel averaging
- **Sepia Tone** - Vintage warm filter with optional vignette effect
- **Gaussian Blur** - Two implementations:
  - Standard 5x5 kernel (~0.14s per frame)
  - Optimized separable convolution (~0.07s per frame - 2x faster!)
- **Edge Detection** - Sobel X and Y filters for detecting vertical and horizontal edges
- **Gradient Magnitude** - Combined Sobel filter visualization
- **Color Quantization** - Posterization effect with reduced color levels

### Advanced Features
- **Face Detection** - Haarcascade-based face detection with bounding boxes
- **Depth Estimation** - Integration with Depth Anything V2 (DA2) network for real-time depth visualization
- **Depth-of-Field Blur** - Simulated camera bokeh effect using depth maps

### Creative Effects
- **Selective Color** - Keep faces colorful while converting background to grayscale
- **Background Blur** - Blur everything except detected faces (portrait mode)
- **Digital Negative** - Color inversion effect
- **Vignette** - Gradual edge darkening effect

### Extensions
- **Video Recording** - Save processed video with applied effects
- **Brightness/Contrast Control** - Real-time adjustment with interactive sliders
- **Interactive Toggles** - Keyboard shortcuts for seamless effect switching

## 🎥 Demo

### Sample Effects

| Original | Grayscale | Sepia + Vignette |
|----------|-----------|------------------|
| ![Original](path/to/original.jpg) | ![Grayscale](path/to/grayscale.jpg) | ![Sepia](path/to/sepia.jpg) |

| Sobel Edge Detection | Depth Estimation | Selective Color Face |
|---------------------|------------------|---------------------|
| ![Sobel](path/to/sobel.jpg) | ![Depth](path/to/depth.jpg) | ![Face](path/to/face-color.jpg) |

## 🚀 Installation

### Prerequisites
```bash
# OpenCV 4.x
# C++11 or higher
# CMake 3.10+
# A webcam or video input device
```

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/video-filter-app.git
cd video-filter-app
```

2. **Install OpenCV**

**macOS:**
```bash
brew install opencv
```

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install libopencv-dev
```

**Windows:**
Download from [OpenCV releases](https://opencv.org/releases/)

3. **Build the project**
```bash
mkdir build
cd build
cmake ..
make
```

4. **Download Depth Model (for Task 11)**
- Download the Depth Anything V2 model files
- Place them in the `models/` directory

## 💻 Usage

### Run the application
```bash
./videoFilter
```

### Basic Workflow
1. Launch the application
2. Position yourself in front of the camera
3. Press keyboard shortcuts to apply different effects
4. Use sliders to adjust brightness/contrast
5. Press 'r' to record video with effects
6. Press 'q' to quit

## ⌨️ Keyboard Controls

| Key | Function |
|-----|----------|
| `s` | Save current frame as image |
| `h` | Toggle standard grayscale |
| `g` | Toggle custom grayscale |
| `e` | Toggle sepia filter |
| `v` | Toggle vignette effect |
| `b` | Toggle blur (5x5 Gaussian) |
| `x` | Toggle Sobel X filter |
| `y` | Toggle Sobel Y filter |
| `m` | Toggle gradient magnitude |
| `l` | Toggle quantization (posterize) |
| `f` | Toggle face detection |
| `d` | Toggle depth estimation |
| `p` | Toggle depth blur effect |
| `c` | Toggle selective color (color face, gray background) |
| `k` | Toggle background blur (portrait mode) |
| `n` | Toggle digital negative |
| `r` | Start/stop video recording |
| `q` | Quit application |

### Slider Controls
- **Brightness** - Adjust from 0-100 (default: 50)
- **Contrast** - Adjust from 0-100 (default: 50)

## 🔧 Technical Details

### Image Processing Techniques

#### Grayscale Conversion
OpenCV uses perceptual color weights:
```
Y = 0.114*B + 0.587*G + 0.299*R
```
This accounts for human eye sensitivity to different colors.

#### Custom Grayscale
```
Y = ((255-R) + G + B) / 3
```
Inverts red channel before averaging.

#### Sepia Filter
Applies weighted RGB transformation:
```
newR = 0.393*R + 0.769*G + 0.189*B
newG = 0.349*R + 0.686*G + 0.168*B
newB = 0.272*R + 0.534*G + 0.131*B
```

#### Optimized Blur
Uses separable convolution:
- Standard 5x5: 25 multiplications per pixel
- Separable: 10 multiplications per pixel (5 horizontal + 5 vertical)
- **2x performance improvement!**

#### Vignette Effect
```
distance = sqrt((x - centerX)² + (y - centerY)²)
mask = normalized_distance (0 to 1)
pixel_value = original_value * mask
```

#### Depth Estimation
- Uses Depth Anything V2 (DA2) network
- Generates depth maps for real-time video
- Enables depth-of-field and depth-aware effects

### File Structure
```
.
├── src/
│   ├── main.cpp              # Main application loop
│   ├── filter.cpp            # Filter implementations
│   ├── faceDetect.cpp        # Face detection functions
│   └── depthEstimation.cpp   # DA2 network integration
├── include/
│   ├── filter.h
│   ├── faceDetect.h
│   └── depthEstimation.h
├── models/
│   └── haarcascade_frontalface_default.xml
├── CMakeLists.txt
└── README.md
```

## 📊 Performance

### Benchmark Results
- **Standard Blur (5x5)**: ~0.1403 seconds per frame
- **Optimized Blur (separable)**: ~0.0711 seconds per frame
- **Performance Gain**: ~97% faster (2x speedup)

### Optimization Techniques
- Separable convolution for Gaussian blur
- Efficient memory management
- Minimal frame copying
- Border pixel handling

## 🎯 Future Enhancements

- [ ] Add more artistic filters (oil painting, watercolor)
- [ ] Implement GPU acceleration with CUDA
- [ ] Add real-time style transfer
- [ ] Support for multiple face tracking
- [ ] Export settings presets
- [ ] Add audio processing for recorded videos
- [ ] Implement histogram equalization
- [ ] Add motion detection

## 🤝 Acknowledgments

- **Professor Bruce** - Course material and guidance
- **OpenCV Documentation** - Comprehensive examples and API reference
- **Teaching Assistants** - YouTube tutorials and installation support
- **Atharva Nayak** - Collaboration on Task 11 (Depth Estimation)
- **Depth Anything V2** - Pre-trained depth estimation model

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Akshaj Vivek Raut**

- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

## 📸 Screenshots

### Original Video Feed
Description of the original video capture.

### Applied Filters
Various filter effects demonstrated with descriptions.

### Face Detection
Real-time face detection with bounding boxes.

### Depth Visualization
Depth map generation and depth-blur effects.

---

⭐ If you found this project helpful, please consider giving it a star!

## 🐛 Bug Reports & Feature Requests

Found a bug or have a feature request? Please open an issue on the [Issues](https://github.com/yourusername/video-filter-app/issues) page.

---

**Note**: This project was developed as part of a Computer Vision course (Project 1 - January 2025).