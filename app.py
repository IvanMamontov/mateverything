"""
MatEverything - Interactive Video Matting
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
POINT_RADIUS = 8
MASK_ALPHA = 0.5

OBJECT_COLORS = [
    (102, 126, 234), (234, 102, 126), (102, 234, 186), (234, 186, 102),
    (186, 102, 234), (102, 186, 234), (234, 234, 102), (234, 102, 234),
]

# ============== SAM2 Model (for mask creation) ==============

class SAM2Segmenter:
    """SAM2 model for interactive mask creation."""
    
    def __init__(self):
        self.predictor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_loaded = False
        self.current_image = None
        self.image_set = False
    
    def load_model(self, model_size="large"):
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
            print(f"SAM2 loaded on {self.device}")
            return True
            
        except Exception as e:
            print(f"SAM2 error: {e}")
            return False
    
    def set_image(self, image):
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
        if self.predictor is None or not self.image_set or len(points) == 0:
            return None
        
        points_array = np.array(points, dtype=np.float32)
        labels_array = np.array(labels, dtype=np.int32)
        
        masks, scores, _ = self.predictor.predict(
            point_coords=points_array,
            point_labels=labels_array,
            multimask_output=True,
        )
        
        return masks[np.argmax(scores)]


# ============== MatAnyone Model (for video matting) ==============

class MatAnyoneProcessor:
    """MatAnyone model for video matting."""
    
    def __init__(self):
        self.processor = None
        self.model_loaded = False
    
    def load_model(self):
        if self.model_loaded:
            return True
        
        try:
            from matanyone import InferenceCore
            self.processor = InferenceCore("PeiqingYang/MatAnyone")
            self.model_loaded = True
            print("MatAnyone model loaded")
            return True
        except Exception as e:
            print(f"MatAnyone error: {e}")
            return False
    
    def process_video(self, video_path, mask_path, output_dir, progress_callback=None):
        """Process video with MatAnyone for high-quality alpha matting."""
        if not self.model_loaded:
            if not self.load_model():
                return None, None
        
        try:
            foreground_path, alpha_path = self.processor.process_video(
                input_path=video_path,
                mask_path=mask_path,
                output_path=output_dir,
            )
            return foreground_path, alpha_path
        except Exception as e:
            print(f"MatAnyone processing error: {e}")
            return None, None


# Global instances
sam2_segmenter = SAM2Segmenter()
matanyone_processor = MatAnyoneProcessor()

# ============== Visualization Functions ==============

def get_object_color(index):
    return OBJECT_COLORS[index % len(OBJECT_COLORS)]


def draw_multi_mask_overlay(image, confirmed_masks, current_mask=None):
    if image is None:
        return image
    
    img_array = np.array(image).astype(np.float32)
    
    for i, mask in enumerate(confirmed_masks):
        if mask is None:
            continue
        color = get_object_color(i)
        mask_colored = np.zeros_like(img_array)
        mask_colored[:, :] = color
        
        mask_3d = np.stack([mask, mask, mask], axis=-1) if len(mask.shape) == 2 else mask
        mask_float = (mask_3d > 0).astype(np.float32)
        img_array = img_array * (1 - MASK_ALPHA * mask_float) + mask_colored * (MASK_ALPHA * mask_float)
    
    if current_mask is not None:
        color = get_object_color(len(confirmed_masks))
        mask_colored = np.zeros_like(img_array)
        mask_colored[:, :] = color
        mask_3d = np.stack([current_mask, current_mask, current_mask], axis=-1) if len(current_mask.shape) == 2 else current_mask
        mask_float = (mask_3d > 0).astype(np.float32)
        img_array = img_array * (1 - MASK_ALPHA * mask_float) + mask_colored * (MASK_ALPHA * mask_float)
    
    return Image.fromarray(img_array.astype(np.uint8))


def draw_points_on_image(image, points):
    if image is None:
        return None
    
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    
    for x, y, is_positive in points:
        color = POSITIVE_COLOR if is_positive else NEGATIVE_COLOR
        draw.ellipse([x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS],
                    fill=color, outline=(255, 255, 255), width=2)
        if is_positive:
            draw.line([(x - 4, y), (x + 4, y)], fill=(255, 255, 255), width=2)
            draw.line([(x, y - 4), (x, y + 4)], fill=(255, 255, 255), width=2)
        else:
            draw.line([(x - 4, y), (x + 4, y)], fill=(255, 255, 255), width=2)
    
    return img_copy


def create_visualization(original_image, confirmed_masks, current_points, current_mask):
    if original_image is None:
        return None
    viz = draw_multi_mask_overlay(original_image, confirmed_masks, current_mask)
    return draw_points_on_image(viz, current_points)


def combine_masks(masks):
    valid_masks = [m for m in masks if m is not None]
    if not valid_masks:
        return None
    combined = np.zeros_like(valid_masks[0], dtype=np.float32)
    for mask in valid_masks:
        combined = np.maximum(combined, mask.astype(np.float32))
    return (combined > 0).astype(np.uint8) * 255


# ============== Video Matting with MatAnyone ==============

def process_video_matting(video_path, confirmed_masks, progress=gr.Progress()):
    """Process video using MatAnyone model for high-quality matting."""
    if video_path is None:
        return None, None, "Please upload a video"
    
    if not confirmed_masks or all(m is None for m in confirmed_masks):
        return None, None, "Please add at least one object to the mask"
    
    progress(0, desc="Preparing mask...")
    
    # Combine all masks
    combined_mask = combine_masks(confirmed_masks)
    if combined_mask is None:
        return None, None, "No valid masks"
    
    # Create temp directory for processing
    temp_dir = tempfile.mkdtemp()
    mask_path = os.path.join(temp_dir, "mask.png")
    output_dir = os.path.join(temp_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save mask as PNG
    import cv2
    
    # Get video dimensions to resize mask if needed
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    # Resize mask to match video
    if combined_mask.shape[:2] != (height, width):
        combined_mask = cv2.resize(combined_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    
    cv2.imwrite(mask_path, combined_mask)
    
    progress(0.1, desc="Loading MatAnyone model...")
    
    # Load MatAnyone if needed
    if not matanyone_processor.load_model():
        # Fallback to simple matting if MatAnyone fails
        return fallback_matting(video_path, combined_mask, progress)
    
    progress(0.2, desc="Running MatAnyone video matting...")
    
    # Process with MatAnyone
    foreground_path, alpha_path = matanyone_processor.process_video(
        video_path, mask_path, output_dir
    )
    
    if foreground_path is None or alpha_path is None:
        return fallback_matting(video_path, combined_mask, progress)
    
    progress(1.0, desc="Done!")
    
    return foreground_path, alpha_path, f"MatAnyone matting complete: {total_frames} frames at {width}x{height}"


def fallback_matting(video_path, mask, progress):
    """Fallback simple matting when MatAnyone is not available."""
    import cv2
    
    progress(0.3, desc="Using fallback matting (MatAnyone not available)...")
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    temp_dir = tempfile.mkdtemp()
    composite_path = os.path.join(temp_dir, "foreground.mp4")
    alpha_path = os.path.join(temp_dir, "alpha.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    composite_writer = cv2.VideoWriter(composite_path, fourcc, fps, (width, height))
    alpha_writer = cv2.VideoWriter(alpha_path, fourcc, fps, (width, height))
    
    # Resize mask
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    
    alpha = mask.astype(np.float32) / 255.0
    alpha_3d = np.stack([alpha, alpha, alpha], axis=-1)
    bg_color = np.array([0, 177, 64], dtype=np.float32)  # Green
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
        background = np.full_like(frame_rgb, bg_color)
        
        composite = (frame_rgb * alpha_3d + background * (1 - alpha_3d)).astype(np.uint8)
        alpha_frame = (alpha * 255).astype(np.uint8)
        alpha_rgb = np.stack([alpha_frame, alpha_frame, alpha_frame], axis=-1)
        
        composite_writer.write(cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))
        alpha_writer.write(alpha_rgb)
        
        frame_idx += 1
        if frame_idx % 10 == 0:
            progress(0.3 + 0.6 * (frame_idx / total_frames), desc=f"Frame {frame_idx}/{total_frames}")
    
    cap.release()
    composite_writer.release()
    alpha_writer.release()
    
    progress(1.0, desc="Done (fallback mode)")
    
    return composite_path, alpha_path, f"Fallback matting: {frame_idx} frames (install MatAnyone for better quality)"


# ============== UI Event Handlers ==============

def get_video_info(video_path):
    if video_path is None:
        return gr.update(maximum=100, value=0), None, [], None, [], None, "No video uploaded"
    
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
            first_frame, [], None, [], None,
            f"Loaded: {total_frames} frames, {fps:.1f} fps, {duration:.1f}s"
        )
    except Exception as e:
        return gr.update(maximum=100, value=0), None, [], None, [], None, f"Error: {str(e)}"


def extract_frame(video_path, frame_number, confirmed_masks):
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
            obj_count = len([m for m in confirmed_masks if m is not None])
            return frame_rgb, [], None, f"Frame {int(frame_number)}/{total_frames} ({timestamp:.2f}s) | {obj_count} objects"
        return None, [], None, "Failed to read frame"
    except Exception as e:
        return None, [], None, f"Error: {str(e)}"


def add_point_and_segment(original_image, current_points, confirmed_masks, click_mode, evt: gr.SelectData):
    if original_image is None:
        return None, current_points, None, "No image"
    
    x, y = evt.index[0], evt.index[1]
    is_positive = (click_mode == "Positive (include)")
    new_points = current_points + [(x, y, is_positive)]
    
    sam2_segmenter.set_image(original_image)
    current_mask = sam2_segmenter.predict(
        [(p[0], p[1]) for p in new_points],
        [1 if p[2] else 0 for p in new_points]
    )
    
    viz = create_visualization(original_image, confirmed_masks, new_points, current_mask)
    pos = sum(1 for p in new_points if p[2])
    neg = len(new_points) - pos
    obj = len([m for m in confirmed_masks if m is not None])
    
    return viz, new_points, current_mask, f"Current: {pos}+, {neg}- | Objects: {obj}"


def add_object(original_image, current_points, current_mask, confirmed_masks):
    if current_mask is None:
        return None, [], None, confirmed_masks, None, "No selection"
    
    new_masks = confirmed_masks + [current_mask.copy()]
    combined = combine_masks(new_masks)
    combined_img = Image.fromarray(combined) if combined is not None else None
    viz = create_visualization(original_image, new_masks, [], None)
    
    return viz, [], None, new_masks, combined_img, f"Object {len(new_masks)} added"


def remove_last(original_image, confirmed_masks):
    if not confirmed_masks:
        return None, [], None, "No objects"
    
    new_masks = confirmed_masks[:-1]
    combined = combine_masks(new_masks)
    combined_img = Image.fromarray(combined) if combined is not None else None
    viz = create_visualization(original_image, new_masks, [], None)
    
    return viz, new_masks, combined_img, f"Removed. Remaining: {len(new_masks)}"


def clear_current(original_image, confirmed_masks):
    viz = create_visualization(original_image, confirmed_masks, [], None)
    return viz, [], None, "Current cleared"


def clear_all(original_image):
    return original_image, [], None, [], None, "All cleared"


def undo_point(original_image, current_points, confirmed_masks):
    if not current_points:
        viz = create_visualization(original_image, confirmed_masks, [], None)
        return viz, [], None, "No points"
    
    new_points = current_points[:-1]
    if not new_points:
        viz = create_visualization(original_image, confirmed_masks, [], None)
        return viz, [], None, "Points cleared"
    
    sam2_segmenter.set_image(original_image)
    mask = sam2_segmenter.predict(
        [(p[0], p[1]) for p in new_points],
        [1 if p[2] else 0 for p in new_points]
    )
    viz = create_visualization(original_image, confirmed_masks, new_points, mask)
    
    return viz, new_points, mask, f"Points: {len(new_points)}"


# ============== Gradio Interface ==============

def create_app():
    with gr.Blocks(title="MatEverything") as app:
        
        original_frame = gr.State(None)
        current_points = gr.State([])
        current_mask = gr.State(None)
        confirmed_masks = gr.State([])
        
        gr.HTML(DESCRIPTION)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload Video")
                input_video = gr.Video(label="Input Video", height=180)
                
                gr.Markdown("### 2. Select Frame")
                frame_slider = gr.Slider(minimum=0, maximum=100, value=0, step=1, label="Frame")
                
                gr.Markdown("### 3. Click to Segment (SAM2)")
                click_mode = gr.Radio(
                    choices=["Positive (include)", "Negative (exclude)"],
                    value="Positive (include)", label="Mode"
                )
                
                with gr.Row():
                    undo_btn = gr.Button("Undo", size="sm")
                    clear_current_btn = gr.Button("Clear Current", size="sm")
                
                annotated_frame = gr.Image(label="Click to segment", type="pil", height=300, interactive=True)
                
                add_object_btn = gr.Button("+ Add Object", variant="primary", size="lg")
                
                with gr.Row():
                    remove_last_btn = gr.Button("Remove Last", size="sm")
                    clear_all_btn = gr.Button("Clear All", variant="stop", size="sm")
            
            with gr.Column(scale=1):
                gr.Markdown("### 4. Combined Mask")
                combined_mask_output = gr.Image(label="All objects mask", type="pil", height=150)
                
                gr.Markdown("### 5. Run MatAnyone Matting")
                process_btn = gr.Button("Run Video Matting", variant="primary", size="lg")
                status_text = gr.Textbox(label="Status", interactive=False)
                
                with gr.Tabs():
                    with gr.TabItem("Foreground"):
                        foreground_video = gr.Video(label="Foreground", height=180)
                    with gr.TabItem("Alpha"):
                        alpha_video = gr.Video(label="Alpha Matte", height=180)
                
                gr.Markdown("""
                <div style="padding: 10px; background: rgba(102, 126, 234, 0.1); border-radius: 8px;">
                </div>
                """)
        
        # Events
        input_video.change(
            get_video_info, [input_video],
            [frame_slider, original_frame, current_points, current_mask, confirmed_masks, combined_mask_output, status_text]
        ).then(lambda img: img, [original_frame], [annotated_frame])
        
        frame_slider.release(
            extract_frame, [input_video, frame_slider, confirmed_masks],
            [original_frame, current_points, current_mask, status_text]
        ).then(create_visualization, [original_frame, confirmed_masks, current_points, current_mask], [annotated_frame])
        
        annotated_frame.select(
            add_point_and_segment, [original_frame, current_points, confirmed_masks, click_mode],
            [annotated_frame, current_points, current_mask, status_text]
        )
        
        add_object_btn.click(
            add_object, [original_frame, current_points, current_mask, confirmed_masks],
            [annotated_frame, current_points, current_mask, confirmed_masks, combined_mask_output, status_text]
        )
        
        remove_last_btn.click(
            remove_last, [original_frame, confirmed_masks],
            [annotated_frame, confirmed_masks, combined_mask_output, status_text]
        )
        
        undo_btn.click(
            undo_point, [original_frame, current_points, confirmed_masks],
            [annotated_frame, current_points, current_mask, status_text]
        )
        
        clear_current_btn.click(
            clear_current, [original_frame, confirmed_masks],
            [annotated_frame, current_points, current_mask, status_text]
        )
        
        clear_all_btn.click(
            clear_all, [original_frame],
            [annotated_frame, current_points, current_mask, confirmed_masks, combined_mask_output, status_text]
        )
        
        process_btn.click(
            process_video_matting, [input_video, confirmed_masks],
            [foreground_video, alpha_video, status_text]
        )
    
    return app


if __name__ == "__main__":
    Path("inputs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    
    print("Loading SAM2...")
    sam2_segmenter.load_model("large")
    
    print("Pre-loading MatAnyone...")
    matanyone_processor.load_model()
    
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=THEME,
    )
