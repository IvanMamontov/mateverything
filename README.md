x# MatEverything

A Gradio demo framework for video and image processing applications.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Gradio](https://img.shields.io/badge/Gradio-5.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

MatEverything provides a ready-to-use template for building interactive ML demos with:

- **Image Processing** — Upload and process images with customizable effects
- **Video Processing** — Frame-by-frame video analysis and processing
- **Interactive Editor** — Click-to-select mask creation
- **Gallery** — Showcase your model's capabilities

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/mateverything.git
cd mateverything

# Install dependencies
pip install -r requirements.txt

# Launch the demo
python app.py
```

The demo will be available at `http://localhost:7860`

### Share Publicly

To create a public shareable link:

```python
demo.launch(share=True)
```

## Project Structure

```
mateverything/
├── app.py              # Main Gradio application
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── inputs/
│   ├── video/          # Input video files
│   └── mask/           # Input mask files
├── outputs/            # Processing results
├── assets/             # UI assets (logos, icons)
└── examples/           # Example images for gallery
```

## Customization

### Adding Your Models

1. Create a `models/` directory
2. Add your model files and weights
3. Update the processing functions in `app.py`:

```python
def process_image_with_mask(input_image, mask_image, processing_mode, intensity):
    """Replace this with your model inference."""
    # Load your model
    # model = YourModel.load("models/your_model.pth")
    
    # Run inference
    # result = model.predict(input_image, mask_image)
    
    return result, "Processing complete"
```

### Customizing the UI

Modify the CSS variables in `CUSTOM_CSS`:

```css
:root {
    --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    --secondary-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    --success-gradient: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
}
```

## Usage

### Image Processing

1. Upload an image in the **Image Processing** tab
2. Optionally upload a mask
3. Select a processing mode
4. Adjust intensity
5. Click **Process Image**

### Video Processing

1. Upload a video in the **Video Processing** tab
2. Click **Extract First Frame** to get the reference frame
3. Create or upload a mask
4. Click **Process Video**

### Interactive Editor

1. Go to the **Interactive Editor** tab
2. Upload an image
3. Draw/sketch on the image to create masks
4. Click **Generate Mask**
5. Apply the mask to your processing pipeline

## API Reference

### Main Functions

| Function | Description |
|----------|-------------|
| `process_image_with_mask()` | Process single images with optional masks |
| `process_video_placeholder()` | Process video files frame by frame |
| `extract_first_frame()` | Extract the first frame from video |
| `create_mask_from_points()` | Generate masks from user interactions |

## Dependencies

- `gradio>=5.0.0` — Web UI framework
- `numpy>=1.24.0` — Numerical operations
- `pillow>=10.0.0` — Image processing
- `opencv-python>=4.8.0` — Video processing
- `ffmpeg-python>=0.2.0` — Video encoding

## Acknowledgements

- Structure inspired by [MatAnyone](https://github.com/pq-yang/MatAnyone)
- Built with [Gradio](https://gradio.app)

## License

This project is licensed under the MIT License.
