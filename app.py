"""
MatEverything - Interactive Video Matting
Real-time SAM2 segmentation with video matting output.
"""

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
import torch
import tempfile
import os

# ============== Configuration ==============
DESCRIPTION = """
<div style="text-align: center; max-width: 800px; margin: 0 auto;">
    <h1 style="font-weight: 900; margin-bottom: 10px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
        MatEverything
    </h1>
</div>
"""

CUSTOM_CSS = """
:root {
    --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    --positive-color: #22c55e;
    --negative-color: #ef4444;
}

.gradio-container {
    font-family: 'Outfit', 'SF Pro Display', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%) !important;
    min-height: 100vh;
}

.primary-btn {
    background: var(--primary-gradient) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 12px 28px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
}

label {
    font-weight: 600 !important;
    color: #333 !important;
}

footer {
    display: none !important;
}
"""

THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="pink",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Outfit"),
)

# Visual settings
POSITIVE_COLOR = (34, 197, 94)
NEGATIVE_COLOR = (239, 68, 68)
MASK_COLOR = (102, 126, 234)
MASK_ALPHA = 0.5
POINT_RADIUS = 8

# Background color for composite (green screen style)
BACKGROUND_COLOR = (0, 177, 64)  # Green

# ============== SAM2 Model ==============

class SAM2Segmenter:
    """SAM2 model wrapper for real-time point-based segmentation."""
    
    def __init__(self):
        self.predictor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_loaded = False
        self.current_image = None
        self.image_set = False
    
    def load_model(self, model_size="large"):
        """Load SAM2 model."""
        if self.model_loaded:
            return True
        
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            
            model_configs = {
                "tiny": ("sam2_hiera_t.yaml", "sam2_hiera_tiny.pt"),
                "small": ("sam2_hiera_s.yaml", "sam2_hiera_small.pt"),
                "base": ("sam2_hiera_b+.yaml", "sam2_hiera_base_plus.pt"),
                "large": ("sam2_hiera_l.yaml", "sam2_hiera_large.pt"),
            }
            
            config, checkpoint = model_configs.get(model_size, model_configs["large"])
            
            try:
                sam2_model = build_sam2(config, checkpoint, device=self.device)
            except Exception:
                from sam2.build_sam import build_sam2_hf
                hf_models = {
                    "tiny": "facebook/sam2-hiera-tiny",
                    "small": "facebook/sam2-hiera-small", 
                    "base": "facebook/sam2-hiera-base-plus",
                    "large": "facebook/sam2-hiera-large",
                }
                sam2_model = build_sam2_hf(hf_models[model_size], device=self.device)
            
            self.predictor = SAM2ImagePredictor(sam2_model)
            self.model_loaded = True
            print(f"SAM2 model loaded on {self.device}")
            return True
            
        except ImportError as e:
            print(f"SAM2 import error: {e}")
            return False
        except Exception as e:
            print(f"Error loading SAM2 model: {e}")
            return False
    
    def set_image(self, image):
        """Set the image for segmentation."""
        if not self.model_loaded:
            if not self.load_model():
                return False
        
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image
        
        if self.current_image is not None and np.array_equal(self.current_image, image_np):
            return True
        
        self.current_image = image_np
        self.predictor.set_image(image_np)
        self.image_set = True
        return True
    
    def predict(self, points, labels):
        """Predict mask from points."""
        if self.predictor is None or not self.image_set:
            return None
        
        if len(points) == 0:
            return None
        
        points_array = np.array(points, dtype=np.float32)
        labels_array = np.array(labels, dtype=np.int32)
        
        masks, scores, logits = self.predictor.predict(
            point_coords=points_array,
            point_labels=labels_array,
            multimask_output=True,
        )
        
        best_idx = np.argmax(scores)
        return masks[best_idx]
    
    def reset(self):
        """Reset image state."""
        self.current_image = None
        self.image_set = False


# Global SAM2 instance
sam2_segmenter = SAM2Segmenter()

# ============== Visualization Functions ==============

def draw_mask_overlay(image, mask, color=MASK_COLOR, alpha=MASK_ALPHA):
    """Draw semi-transparent mask overlay on image."""
    if image is None or mask is None:
        return image
    
    img_array = np.array(image).astype(np.float32)
    mask_colored = np.zeros_like(img_array)
    mask_colored[:, :] = color
    
    if len(mask.shape) == 2:
        mask_3d = np.stack([mask, mask, mask], axis=-1)
    else:
        mask_3d = mask
    
    mask_float = (mask_3d > 0).astype(np.float32)
    blended = img_array * (1 - alpha * mask_float) + mask_colored * (alpha * mask_float)
    
    return Image.fromarray(blended.astype(np.uint8))


def draw_points_on_image(image, points):
    """Draw positive and negative points on the image."""
    if image is None:
        return None
    
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    
    for point in points:
        x, y, is_positive = point
        color = POSITIVE_COLOR if is_positive else NEGATIVE_COLOR
        
        draw.ellipse(
            [x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS],
            fill=color,
            outline=(255, 255, 255),
            width=2
        )
        
        symbol_color = (255, 255, 255)
        if is_positive:
            draw.line([(x - 4, y), (x + 4, y)], fill=symbol_color, width=2)
            draw.line([(x, y - 4), (x, y + 4)], fill=symbol_color, width=2)
        else:
            draw.line([(x - 4, y), (x + 4, y)], fill=symbol_color, width=2)
    
    return img_copy


def create_visualization(original_image, points, mask):
    """Create full visualization with mask overlay and points."""
    if original_image is None:
        return None
    
    if mask is not None:
        viz = draw_mask_overlay(original_image, mask)
    else:
        viz = original_image.copy()
    
    viz = draw_points_on_image(viz, points)
    return viz


# ============== Video Matting Functions ==============

def apply_mask_to_frame(frame, mask, background_color=BACKGROUND_COLOR):
    """
    Apply mask to frame: extract foreground and composite on colored background.
    
    Returns:
        composite: Frame with foreground on colored background
        alpha: Grayscale alpha matte
    """
    if len(mask.shape) == 2:
        alpha = mask.astype(np.float32)
    else:
        alpha = mask[:, :, 0].astype(np.float32)
    
    # Normalize alpha to 0-1
    if alpha.max() > 1:
        alpha = alpha / 255.0
    
    # Expand alpha to 3 channels
    alpha_3d = np.stack([alpha, alpha, alpha], axis=-1)
    
    # Create background
    background = np.zeros_like(frame)
    background[:, :] = background_color
    
    # Composite: foreground * alpha + background * (1 - alpha)
    composite = (frame.astype(np.float32) * alpha_3d + 
                 background.astype(np.float32) * (1 - alpha_3d))
    composite = np.clip(composite, 0, 255).astype(np.uint8)
    
    # Alpha matte as grayscale image
    alpha_uint8 = (alpha * 255).astype(np.uint8)
    alpha_rgb = np.stack([alpha_uint8, alpha_uint8, alpha_uint8], axis=-1)
    
    return composite, alpha_rgb


def process_video_matting(video_path, mask_image, points, original_frame, background_type, progress=gr.Progress()):
    """
    Process video with matting using SAM2.
    Propagates mask through video frames.
    """
    if video_path is None:
        return None, None, "Please upload a video"
    
    if mask_image is None:
        return None, None, "Please create a mask first by clicking on the image"
    
    import cv2
    
    # Get background color based on selection
    bg_colors = {
        "Green": (0, 177, 64),
        "Blue": (0, 71, 171),
        "Red": (220, 53, 69),
        "White": (255, 255, 255),
        "Black": (0, 0, 0),
    }
    bg_color = bg_colors.get(background_type, (0, 177, 64))
    
    progress(0, desc="Initializing...")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create temporary output files
    temp_dir = tempfile.mkdtemp()
    composite_path = os.path.join(temp_dir, "foreground.mp4")
    alpha_path = os.path.join(temp_dir, "alpha.mp4")
    
    # Video writers
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    composite_writer = cv2.VideoWriter(composite_path, fourcc, fps, (width, height))
    alpha_writer = cv2.VideoWriter(alpha_path, fourcc, fps, (width, height))
    
    # Get reference mask
    reference_mask = np.array(mask_image)
    if len(reference_mask.shape) == 3:
        reference_mask = reference_mask[:, :, 0]
    
    # Resize mask if needed
    if reference_mask.shape[:2] != (height, width):
        reference_mask = cv2.resize(reference_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    
    # Get points for SAM2 tracking
    point_coords = [(p[0], p[1]) for p in points] if points else []
    point_labels = [1 if p[2] else 0 for p in points] if points else []
    
    progress(0.1, desc="Processing frames...")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # For first frame, use the reference mask
        # For subsequent frames, run SAM2 with the same points
        if frame_idx == 0 or not point_coords:
            current_mask = reference_mask
        else:
            # Re-run SAM2 on this frame with the same points
            sam2_segmenter.set_image(frame_rgb)
            predicted_mask = sam2_segmenter.predict(point_coords, point_labels)
            if predicted_mask is not None:
                current_mask = (predicted_mask * 255).astype(np.uint8)
            else:
                current_mask = reference_mask
        
        # Apply matting
        composite, alpha_frame = apply_mask_to_frame(frame_rgb, current_mask, bg_color)
        
        # Convert back to BGR for video writer
        composite_bgr = cv2.cvtColor(composite, cv2.COLOR_RGB2BGR)
        alpha_bgr = cv2.cvtColor(alpha_frame, cv2.COLOR_RGB2BGR)
        
        composite_writer.write(composite_bgr)
        alpha_writer.write(alpha_bgr)
        
        frame_idx += 1
        if frame_idx % 10 == 0:
            progress(0.1 + 0.8 * (frame_idx / total_frames), 
                    desc=f"Processing frame {frame_idx}/{total_frames}")
    
    cap.release()
    composite_writer.release()
    alpha_writer.release()
    
    progress(0.95, desc="Finalizing...")
    
    # Convert to H.264 for better compatibility
    final_composite = os.path.join(temp_dir, "foreground_final.mp4")
    final_alpha = os.path.join(temp_dir, "alpha_final.mp4")
    
    try:
        os.system(f'ffmpeg -y -i "{composite_path}" -c:v libx264 -preset fast -crf 23 "{final_composite}" -loglevel quiet')
        os.system(f'ffmpeg -y -i "{alpha_path}" -c:v libx264 -preset fast -crf 23 "{final_alpha}" -loglevel quiet')
        
        if os.path.exists(final_composite) and os.path.getsize(final_composite) > 0:
            composite_path = final_composite
        if os.path.exists(final_alpha) and os.path.getsize(final_alpha) > 0:
            alpha_path = final_alpha
    except Exception as e:
        print(f"FFmpeg conversion skipped: {e}")
    
    progress(1.0, desc="Done!")
    
    return (
        composite_path,
        alpha_path,
        f"Matting complete: {frame_idx} frames processed at {width}x{height}"
    )


# ============== Processing Functions ==============

def get_video_info(video_path):
    """Get video information and update the frame slider."""
    if video_path is None:
        return gr.update(maximum=100, value=0), None, [], None, "No video uploaded"
    
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        ret, frame = cap.read()
        cap.release()
        
        first_frame = None
        if ret:
            first_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            sam2_segmenter.set_image(first_frame)
        
        return (
            gr.update(maximum=max(1, total_frames - 1), value=0),
            first_frame,
            [],
            None,
            f"Loaded: {total_frames} frames, {fps:.1f} fps, {duration:.1f}s"
        )
    except Exception as e:
        return gr.update(maximum=100, value=0), None, [], None, f"Error: {str(e)}"


def extract_frame(video_path, frame_number):
    """Extract a specific frame from the video."""
    if video_path is None:
        return None, [], None, "No video uploaded"
    
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        ret, frame = cap.read()
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        if ret:
            frame_rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp = frame_number / fps if fps > 0 else 0
            sam2_segmenter.set_image(frame_rgb)
            
            return (
                frame_rgb,
                [],
                None,
                f"Frame {int(frame_number)}/{total_frames} ({timestamp:.2f}s)"
            )
        return None, [], None, "Failed to read frame"
    except Exception as e:
        return None, [], None, f"Error: {str(e)}"


def add_point_and_segment(original_image, points, current_mask, click_mode, evt: gr.SelectData):
    """Add a point and run SAM2 segmentation immediately."""
    if original_image is None:
        return None, points, None, None, "No image to click on"
    
    x, y = evt.index[0], evt.index[1]
    is_positive = (click_mode == "Positive (include)")
    
    new_points = points + [(x, y, is_positive)]
    
    all_points = [(p[0], p[1]) for p in new_points]
    all_labels = [1 if p[2] else 0 for p in new_points]
    
    sam2_segmenter.set_image(original_image)
    mask = sam2_segmenter.predict(all_points, all_labels)
    
    viz = create_visualization(original_image, new_points, mask)
    
    mask_image = None
    if mask is not None:
        mask_uint8 = (mask * 255).astype(np.uint8)
        mask_image = Image.fromarray(mask_uint8)
    
    pos_count = sum(1 for p in new_points if p[2])
    neg_count = len(new_points) - pos_count
    
    return viz, new_points, mask, mask_image, f"Points: {pos_count}+, {neg_count}- | Mask updated"


def clear_points(original_image):
    """Clear all points and mask."""
    return original_image, [], None, None, "Cleared"


def undo_point(original_image, points, current_mask):
    """Remove the last point and re-run segmentation."""
    if not points:
        return original_image, [], None, None, "No points to undo"
    
    new_points = points[:-1]
    
    if not new_points:
        return original_image, [], None, None, "All points removed"
    
    all_points = [(p[0], p[1]) for p in new_points]
    all_labels = [1 if p[2] else 0 for p in new_points]
    
    sam2_segmenter.set_image(original_image)
    mask = sam2_segmenter.predict(all_points, all_labels)
    
    viz = create_visualization(original_image, new_points, mask)
    
    mask_image = None
    if mask is not None:
        mask_uint8 = (mask * 255).astype(np.uint8)
        mask_image = Image.fromarray(mask_uint8)
    
    pos_count = sum(1 for p in new_points if p[2])
    neg_count = len(new_points) - pos_count
    
    return viz, new_points, mask, mask_image, f"Points: {pos_count}+, {neg_count}- | Mask updated"


# ============== Gradio Interface ==============

def create_app():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="MatEverything") as app:
        
        original_frame = gr.State(None)
        points_state = gr.State([])
        mask_state = gr.State(None)
        
        gr.HTML(DESCRIPTION)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload Video")
                input_video = gr.Video(
                    label="Input Video",
                    height=250,
                )
                
                gr.Markdown("### 2. Select Frame")
                frame_slider = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=0,
                    step=1,
                    label="Frame",
                )
                
                gr.Markdown("### 3. Click to Segment")
                click_mode = gr.Radio(
                    choices=["Positive (include)", "Negative (exclude)"],
                    value="Positive (include)",
                    label="Click Mode",
                )
                
                with gr.Row():
                    undo_btn = gr.Button("Undo", variant="secondary", size="sm")
                    clear_btn = gr.Button("Clear", variant="secondary", size="sm")
                
                annotated_frame = gr.Image(
                    label="Click to add points - mask updates live",
                    type="pil",
                    height=350,
                    interactive=True,
                )
            
            with gr.Column(scale=1):
                gr.Markdown("### 4. Mask Preview")
                mask_output = gr.Image(
                    label="Generated Mask",
                    type="pil",
                    height=180,
                )
                
                gr.Markdown("### 5. Run Matting")
                background_type = gr.Dropdown(
                    choices=["Green", "Blue", "Red", "White", "Black"],
                    value="Green",
                    label="Background Color",
                )
                
                process_btn = gr.Button(
                    "Run Video Matting",
                    variant="primary",
                    size="lg",
                )
                
                status_text = gr.Textbox(
                    label="Status",
                    interactive=False,
                    placeholder="Upload a video to begin...",
                )
                
                with gr.Tabs():
                    with gr.TabItem("Foreground"):
                        foreground_video = gr.Video(
                            label="Foreground on Background",
                            height=220,
                        )
                    with gr.TabItem("Alpha Matte"):
                        alpha_video = gr.Video(
                            label="Alpha Matte",
                            height=220,
                        )
        
        # Event Handlers
        input_video.change(
            fn=get_video_info,
            inputs=[input_video],
            outputs=[frame_slider, original_frame, points_state, mask_state, status_text],
        ).then(
            fn=lambda img: img,
            inputs=[original_frame],
            outputs=[annotated_frame],
        )
        
        frame_slider.release(
            fn=extract_frame,
            inputs=[input_video, frame_slider],
            outputs=[original_frame, points_state, mask_state, status_text],
        ).then(
            fn=lambda img: img,
            inputs=[original_frame],
            outputs=[annotated_frame],
        ).then(
            fn=lambda: None,
            outputs=[mask_output],
        )
        
        annotated_frame.select(
            fn=add_point_and_segment,
            inputs=[original_frame, points_state, mask_state, click_mode],
            outputs=[annotated_frame, points_state, mask_state, mask_output, status_text],
        )
        
        undo_btn.click(
            fn=undo_point,
            inputs=[original_frame, points_state, mask_state],
            outputs=[annotated_frame, points_state, mask_state, mask_output, status_text],
        )
        
        clear_btn.click(
            fn=clear_points,
            inputs=[original_frame],
            outputs=[annotated_frame, points_state, mask_state, mask_output, status_text],
        )
        
        process_btn.click(
            fn=process_video_matting,
            inputs=[input_video, mask_output, points_state, original_frame, background_type],
            outputs=[foreground_video, alpha_video, status_text],
        )
    
    return app


# ============== Main Entry Point ==============

if __name__ == "__main__":
    Path("inputs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    
    print("Loading SAM2 model...")
    sam2_segmenter.load_model("large")
    
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=THEME,
    )
