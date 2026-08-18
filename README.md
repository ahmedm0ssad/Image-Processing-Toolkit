# Image Processing Toolkit

A comprehensive Python toolkit for **image enhancement, noise removal, component extraction, and visual enhancement** of challenging, low-quality images. Built for the **Computer Vision (DSAI 352)** mini-project.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-v4.5+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Features

### 1. Component Extraction
- **Circle Detection** — automated circular-object detection via Hough Circle Transform with preprocessing
- **Color-based Segmentation** — HSV-space segmentation to isolate and separate overlapping objects
- **Morphological Operations** — refine and clean extracted components

### 2. Image Enhancement
- **CLAHE** — contrast-limited adaptive histogram equalization
- **Sharpening Filters** — kernel-based sharpening and detail enhancement
- **Histogram Equalization** — contrast and brightness improvement

### 3. Noise Removal
- **Bilateral Filtering** — edge-preserving denoising
- **Median Filtering** — effective against salt-and-pepper noise
- **Frequency-domain Filtering** — Gaussian low-pass filtering

### 4. Visual Enhancement
- Multi-step enhancement chains for poor-visibility images
- Strong sharpening and combined filtering for optimal results

## Repository Structure

```
Image-Processing-Toolkit/
├── image_processing_toolkit.py   # core algorithms + main class
├── config.py                     # centralized configuration
├── utils.py                      # helpers (logging, I/O, validation)
├── requirements.txt
├── setup.py
├── LICENSE
├── media/                        # input images (9 sample images)
└── outputs/                      # generated results
    ├── circle_detection/
    ├── component_extraction/
    ├── image_enhancement/
    ├── noise_removal/
    └── visual_enhancement/
```

## Getting Started

### Installation

```bash
pip install -r requirements.txt
```

### Run the toolkit

```bash
python image_processing_toolkit.py
```

### Usage example

```python
from image_processing_toolkit import ImageProcessingToolkit
from config import Config

config = Config()
toolkit = ImageProcessingToolkit(config.OUTPUT_DIR)

# Detect circles
original, detected = toolkit.detect_circles("media/7 circles.png")

# Enhance a blurry image
enhanced = toolkit.enhance_blurry_image("media/Building.jpg")

# Remove noise
denoised = toolkit.remove_noise("media/Noisy_1.png", method="bilateral")

# Extract color-based components
toolkit.extract_components_by_color("media/Multi_objects_separation.jpeg")
```

All tunable parameters (CLAHE clip limits, filter sizes, HSV color ranges, Hough parameters) live in `config.py`.

## Key Algorithms

| Technique | Use |
|---|---|
| Hough Circle Transform | Circle detection (Gaussian blur + threshold preprocessing) |
| CLAHE | Contrast enhancement (clip limit 2.0, 8×8 tiles) |
| Bilateral filtering | Edge-preserving denoising (d=9, σ_color=75, σ_space=75) |
| Morphological erosion/dilation | Component refinement |
| Median / frequency-domain filters | Salt-and-pepper & Gaussian noise |

## Applications

- **Medical imaging** — enhance X-rays, MRIs
- **Document digitization** — clean scans, improve OCR accuracy
- **Quality control** — defect and anomaly detection
- **Computer vision pipelines** — preprocessing for ML models
- **Photography** — restore old or damaged photos

## License

MIT — see [LICENSE](LICENSE).

## Author

**Ahmed Mossad** — Data Science & AI, Zewail City

- GitHub: [@ahmedm0ssad](https://github.com/ahmedm0ssad)
- LinkedIn: [Ahmed Mossad](https://linkedin.com/in/ahmed-mossad-4528202b2)