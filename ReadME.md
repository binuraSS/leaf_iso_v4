# 🍃 Leaf Isolation Pipeline - Phase 2

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO%20%2B%20SAM-red.svg)](https://github.com/ultralytics/ultralytics)

A robust, production-ready pipeline for isolating leaves from backgrounds using **YOLOv8** and **SAM 2.1** with advanced quality validation and interactive refinement.

---

## 📋 Table of Contents
- [✨ Features](#-features)
- [🖼️ Examples](#️-examples)
- [🚀 Installation](#-installation)
- [💻 Usage](#-usage)
- [🎮 Interactive Refinement](#-interactive-refinement)
- [📊 Validation & Quality Scoring](#-validation--quality-scoring)
- [⚙️ Configuration](#️-configuration)
- [📁 Project Structure](#-project-structure)
- [🛣️ Roadmap](#️-roadmap)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## ✨ Features

### Core Pipeline
- ✅ **Adaptive Edge Enhancement** - Automatically adjusts sharpening based on image characteristics
- ✅ **Multi-Threshold Mask Selection** - Tests multiple SAM thresholds to find the best mask
- ✅ **Mask Refinement** - Fills holes, removes noise, and smooths edges
- ✅ **Smart Box Selection** - Uses YOLO class filtering to prefer plant/leaf classes
- ✅ **Background Subtraction Fallback** - Traditional methods when SAM fails

### Quality Assurance
- ✅ **Comprehensive Validation** - 6 quality checks (color, shape, symmetry, aspect ratio, size, emptiness)
- ✅ **Quality Scoring** - 0-100% objective quality score with letter grades (A-F)
- ✅ **Visual Feedback** - Quality grade displayed on the output image

### Interactive Features
- ✅ **Interactive Mask Refinement** - Manual mask correction with mouse controls
- ✅ **Parameter Tuning** - Auto-find optimal parameters for each image
- ✅ **Comparison View** - Side-by-side before/after comparison

---

## 🖼️ Examples

### Before & After
| Original | Isolated | Overlay |
|----------|----------|---------|
| ![Original](docs/images/original.jpg) | ![Isolated](docs/images/isolated.jpg) | ![Overlay](docs/images/overlay.jpg) |

### Quality Grading Example
==================================================
VALIDATION RESULTS:
✅ EXCELLENT - High confidence leaf isolation (Confidence: 85.0%)
Green ratio: 45.00% - ✅
Organic score: 0.82 - ✅
Symmetry: 62.00% - ✅
Aspect ratio: 1.45 - ✅
Size ratio: 32.00% - ✅
Empty space: 8.00% - ✅
==================================================
Quality Score: 78.0% (B) - Good
mask_quality: 82.00%
edge_quality: 75.00%
color_quality: 70.00%
completeness: 85.00%
balance: 78.00%

text

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip
- (Optional) NVIDIA GPU with CUDA for faster processing

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/leaf-isolation-pipeline.git
cd leaf-isolation-pipeline
Step 2: Create Virtual Environment

bash
# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
Step 3: Install Dependencies

bash
pip install -r requirements.txt
Step 4: Download Models (Automatic)

The first time you run the pipeline, it will automatically download:

yolov8n.pt (~6 MB)
sam2.1_t.pt (~40 MB)
💻 Usage

Basic Usage

bash
python main.py /path/to/leaf_image.jpg
Advanced Usage

bash
# With debug logging
python main.py leaf.jpg --debug

# With interactive refinement
python main.py leaf.jpg --interactive

# With auto-tuning
python main.py leaf.jpg --auto-tune

# With comparison view
python main.py leaf.jpg --compare

# Skip validation for speed
python main.py leaf.jpg --no-validate

# Skip quality scoring for speed
python main.py leaf.jpg --no-quality

# All features combined
python main.py leaf.jpg --debug --interactive --compare --auto-tune
Command Line Options

Option	Description
image_path	Path to the image file (required)
--debug	Enable debug logging
--no-validate	Skip validation checks
--no-quality	Skip quality scoring
--interactive	Enable interactive mask refinement
--auto-tune	Auto-tune parameters for best results
--compare	Show before/after comparison
🎮 Interactive Refinement

The interactive refinement feature allows you to manually correct the mask when the automatic segmentation isn't perfect. This is especially useful for:

Complex leaf shapes
Occluded leaves
Leaves with similar colors to background
When automatic segmentation misses parts of the leaf
How to Use

1. Launch Interactive Mode

bash
python main.py leaf.jpg --interactive
2. The Interface

When you launch interactive mode, you'll see:

Your image with a green overlay showing the current mask
A brush size indicator (circle) showing your current brush size
Mode indicator showing if you're in Paint, Erase, or Refine mode
Controls guide at the bottom of the window
text
┌─────────────────────────────────────────────────────────────┐
│  Mode: PAINT | Brush: 10 | L: Paint | R: Erase |          │
│  +/-: Size | SPACE: Accept | ESC: Cancel                   │
│                                                             │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                                                       │  │
│  │  ● ← Brush size indicator                            │  │
│  │                                                       │  │
│  │  [Your image with green overlay]                     │  │
│  │                                                       │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
3. Complete Controls Reference

Action	Key / Mouse	Description
Paint (Add)	Left Click + Drag	Add area to mask (paint white)
Erase	Right Click + Drag	Remove area from mask (paint black)
Toggle Mode	r	Switch between Paint/Erase/Refine modes
Increase Brush	+ or =	Make brush bigger
Decrease Brush	- or _	Make brush smaller
Fill Holes	f	Automatically fill holes in mask
Smooth Edges	s	Smooth mask edges
Accept	Space	Apply changes and continue pipeline
Cancel	ESC	Discard changes and use original mask
4. Mode Descriptions

Paint Mode (Default)

Left click and drag to add areas to the mask
The mask will turn green as you paint
Use this to add missing leaf areas
Erase Mode

Right click and drag to remove areas from the mask
The mask will disappear as you erase
Use this to remove background artifacts
Refine Mode

Automatically smooths and cleans the mask
Use this after painting/erasing to clean up edges
5. Tips for Best Results

Before Starting:

Look at the automatic mask and identify what's wrong
Note areas that are missing (need painting) or extra (need erasing)
During Refinement:

Start with a large brush for broad areas
Switch to a small brush for details and edges
Use Paint mode for adding leaf areas
Use Erase mode for removing background
Press s frequently to smooth edges
Finishing Up:

Press f to fill any remaining holes
Press Space when you're satisfied
If you make a mistake, press ESC to start over
6. Example Workflow

text
1. Launch: python main.py leaf.jpg --interactive
2. Identify: Notice the tip of the leaf is missing
3. Paint: Left click and drag to add the missing tip
4. Switch: Press 'r' to switch to Erase mode
5. Erase: Right click to remove a background spot
6. Smooth: Press 's' to smooth the edges
7. Fill: Press 'f' to fill any holes
8. Accept: Press 'Space' to continue
7. Common Use Cases

Problem	Solution
Leaf tip cut off	Use Paint mode to extend the mask
Background included	Use Erase mode to remove background
Holes in the leaf	Press f to fill holes
Jagged edges	Press s to smooth edges
Incorrect initial mask	Press ESC to cancel and try again
📊 Validation & Quality Scoring

Validation Checks

The pipeline performs 6 validation checks to ensure quality:

Check	Description	Passing Criteria
Green Color	Leaf has significant green pixels	>20% green
Organic Shape	Shape is not rectangular	<0.95 convexity
Symmetry	Leaf is somewhat symmetric	>30% symmetry
Aspect Ratio	Proportions are leaf-like	0.3 - 5.0
Size Ratio	Leaf is reasonable size	5% - 80% of image
Emptiness	Minimal empty space	<30% empty
Quality Grades

Grade	Score Range	Label	Description
A	85-100%	Excellent	Perfect isolation, high confidence
B	70-84%	Good	Very good isolation, minor issues
C	55-69%	Fair	Acceptable, some improvements needed
D	40-54%	Poor	Significant issues, may need refinement
F	0-39%	Failed	Isolation likely failed
Sample Output

text
==================================================
VALIDATION RESULTS:
✅ EXCELLENT - High confidence leaf isolation (Confidence: 85.0%)
  Green ratio: 45.00% - ✅
  Organic score: 0.82 - ✅
  Symmetry: 62.00% - ✅
  Aspect ratio: 1.45 - ✅
  Size ratio: 32.00% - ✅
  Empty space: 8.00% - ✅
==================================================
Quality Score: 78.0% (B) - Good
  mask_quality: 82.00%
  edge_quality: 75.00%
  color_quality: 70.00%
  completeness: 85.00%
  balance: 78.00%
⚙️ Configuration

config.json (Optional)

Create a config.json file to customize parameters:

json
{
    "MODELS": {
        "yolo": "yolov8n.pt",
        "sam": "sam2.1_t.pt",
        "yolo_conf": 0.25,
        "sam_imgsz": 1024
    },
    "PROCESSING": {
        "gaussian_sigma": 5,
        "sharpening_strength": 1.5,
        "use_clahe": false,
        "clahe_clip": 2.0,
        "clahe_grid": 8
    },
    "MASK_EXTRACTION": {
        "min_area_ratio": 0.01,
        "coherence_threshold": 0.5,
        "thresholds": [0.5, 0.4, 0.6]
    },
    "BOX_SELECTION": {
        "weights": {
            "area": 0.35,
            "distance": 0.25,
            "aspect": 0.25,
            "confidence": 0.15
        },
        "min_area_ratio": 0.01,
        "aspect_range": [0.5, 3.0],
        "ideal_aspect": 1.5
    }
}
Usage with Config

bash
python main.py leaf.jpg --config config.json
Parameter Descriptions

Parameter	Description	Default
yolo_conf	YOLO confidence threshold	0.25
sam_imgsz	SAM image size	1024
gaussian_sigma	Edge enhancement blur	5
sharpening_strength	Sharpening intensity	1.5
min_area_ratio	Minimum mask area	0.01 (1%)
coherence_threshold	Mask coherence	0.5
📁 Project Structure

text
Leaf_iso_v3/
├── main.py                 # Entry point
├── config.py               # Configuration management
├── requirements.txt        # Dependencies
├── README.md              # This file
├── utils/
│   ├── __init__.py
│   ├── logger.py          # Logging setup
│   └── helpers.py         # Utility functions
└── processing/
    ├── __init__.py
    ├── edge_enhancement.py      # Adaptive edge enhancement
    ├── box_selector.py          # YOLO box selection with class filtering
    ├── mask_extractor.py        # Multi-threshold mask extraction
    ├── isolator.py              # Leaf isolation and cropping
    ├── mask_refinement.py       # Mask cleaning and refinement
    ├── validation.py            # Quality validation checks
    ├── quality_score.py         # Quality scoring and grading
    ├── background_subtraction.py # Fallback methods
    ├── interactive_refinement.py # Interactive mask refinement
    ├── parameter_tuner.py       # Auto-parameter tuning
    └── result_comparison.py     # Before/after comparison
🛣️ Roadmap

✅ Phase 1: Core Stability (COMPLETED)

YOLO + SAM integration
Basic edge enhancement
Single-image processing
Debug logging
✅ Phase 2: Quality & Interactive Features (COMPLETED)

Adaptive edge enhancement
Multi-threshold mask selection
Mask refinement
Validation & quality scoring
Class filtering
Background subtraction fallback
Interactive refinement
Parameter tuning
Comparison view
🔄 Phase 3: Production Readiness (UPCOMING)

Output management (save images, metadata)
GUI application
Model optimization
Testing suite
Documentation
🤝 Contributing

We welcome contributions! Here's how you can help:

Report Bugs - Open an issue with detailed description
Suggest Features - Open an issue with your idea
Submit PRs - Fork the repo and submit a pull request
Improve Documentation - Help us make the docs better
Development Setup




Most Common Commands

bash
# Quick run
python main.py leaf.jpg

# With interactive refinement (recommended for difficult cases)
python main.py leaf.jpg --interactive

# With debug output
python main.py leaf.jpg --debug

# With all features
python main.py leaf.jpg --interactive --compare --auto-tune
Interactive Controls Quick Reference

text
Left Click  → Paint (add to mask)
Right Click → Erase (remove from mask)
r           → Toggle mode (Paint/Erase/Refine)
+ / =       → Increase brush size
- / _       → Decrease brush size
f           → Fill holes
s           → Smooth edges
Space       → Accept & continue
ESC         → Cancel & use original


