# MatEverything

Interactive video matting application for high-quality alpha matte generation.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Gradio](https://img.shields.io/badge/Gradio-6.0+-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-red.svg)

## Overview

### Features

- Click-based multi-object segmentation
- Real-time mask preview with colored overlays
- Support for multiple objects in a single mask
- High-quality alpha matte generation with fine details (hair, edges)
- Foreground extraction with customizable background colors

## Installation

### Prerequisites

- Python 3.11+
- PyTorch 2.5+
- CUDA (recommended for GPU acceleration)

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/yourusername/mateverything.git
cd mateverything

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

# Install MatAnyone (separately to skip problematic cchardet dependency)
pip install --no-deps git+https://github.com/pq-yang/MatAnyone.git
```

### Alternative: Use Install Script

```bash
chmod +x install.sh
bash install.sh
```

## Usage

### Start the Application

```bash
python app.py
```

The application will be available at `http://localhost:7861`

### Workflow

1. **Upload Video** — Load your video file
2. **Select Frame** — Use the slider to choose a reference frame
3. **Segment Objects** — Click to add points:
   - **Positive (green +)** — Areas to include
   - **Negative (red -)** — Areas to exclude
4. **Add Object** — Confirm the current selection and add to mask
5. **Repeat** — Segment additional objects as needed
6. **Run Matting** — Process video with MatAnyone for high-quality output

### Multi-Object Support

Segment multiple objects by:
1. Clicking to segment first object
2. Clicking **+ Add Object** to confirm
3. Clicking to segment next object
4. Repeating until all objects are added
5. Running video matting on combined mask

## Project Structure

```
mateverything/
├── app.py              # Main Gradio application
├── requirements.txt    # Python dependencies
├── install.sh          # Installation script
├── constraints.txt     # Pip constraints
├── inputs/             # Input files
├── outputs/            # Processing results
└── README.md           # This file
```

## Output

The application generates two outputs:

- **Foreground Video** — Extracted subject on colored background (green, blue, red, white, or black)
- **Alpha Matte Video** — Grayscale mask showing transparency (white = foreground, black = background)

## Requirements

Core dependencies:
- `gradio>=6.0.0` — Web UI framework
- `torch>=2.5.1` — PyTorch
- `torchvision>=0.20.1` — Vision utilities
- `sam-2` — Segment Anything Model 2
- `matanyone` — Video matting model
- `kornia`, `einops`, `av` — Additional dependencies

See `requirements.txt` for the complete list.

## Troubleshooting

### cchardet Build Error

If you encounter cchardet build errors on macOS/Python 3.11+:
```bash
pip install faust-cchardet
pip install --no-deps git+https://github.com/pq-yang/MatAnyone.git
```