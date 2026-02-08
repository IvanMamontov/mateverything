"""
MatEverything - Interactive Video Matting
Multi-object segmentation with SAM2 and video matting.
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

.add-object-btn {
    background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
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

# Colors for different objects (up to 10)
OBJECT_COLORS = [
    (102, 126, 234),  # Purple/blue
    (234, 102, 126),  # Pink
    (102, 234, 186),  # Teal
    (234, 186, 102),  # Orange
    (186, 102, 234),  # Violet
    (102, 186, 234),  # Cyan
    (234, 234, 102),  # Yellow
    (234, 102, 234),  # Magenta
    (102, 234, 102),  # Green
    (234, 162, 102),  # Coral
]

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


# Global SAM2 instance
sam2_segmenter = SAM2Segmenter()

# ============== Visualization Functions ==============

def get_object_color(index):
    """Get color for object by index."""
    return OBJECT_COLORS[index % len(OBJECT_COLORS)]


def draw_multi_mask_overlay(image, confirmed_masks, current_mask=None, current_color=None):
    """Draw multiple mask overlays with different colors."""
    if image is None:
        return image
    
    img_array = np.array(image).astype(np.float32)
    
    # Draw confirmed masks
    for i, mask in enumerate(confirmed_masks):
        if mask is None:
            continue
        color = get_object_color(i)
        mask_colored = np.zeros_like(img_array)
        mask_colored[:, :] = color
        
        if len(mask.shape) == 2:
            mask_3d = np.stack([mask, mask, mask], axis=-1)
        else:
            mask_3d = mask
        
        mask_float = (mask_3d > 0).astype(np.float32)
        img_array = img_array * (1 - MASK_ALPHA * mask_float) + mask_colored * (MASK_ALPHA * mask_float)
    
    # Draw current working mask
    if current_mask is not None:
        color = current_color if current_color else get_object_color(len(confirmed_masks))
        mask_colored = np.zeros_like(img_array)
        mask_colored[:, :] = color
        
        if len(current_mask.shape) == 2:
            mask_3d = np.stack([current_mask, current_mask, current_mask], axis=-1)
        else:
            mask_3d = current_mask
        
        mask_float = (mask_3d > 0).astype(np.float32)
        img_array = img_array * (1 - MASK_ALPHA * mask_float) + mask_colored * (MASK_ALPHA * mask_float)
    
    return Image.fromarray(img_array.astype(np.uint8))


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


def create_visualization(original_image, confirmed_masks, current_points, current_mask):
    """Create full visualization with all masks and current points."""
    if original_image is None:
        return None
    
    # Draw all masks
    viz = draw_multi_mask_overlay(original_image, confirmed_masks, current_mask)
    
    # Add current points on top
    viz = draw_points_on_image(viz, current_points)
    
    return viz


def combine_masks(masks):
    """Combine multiple masks into one."""
    if not masks:
        return None
    
    # Filter out None masks
    valid_masks = [m for m in masks if m is not None]
    if not valid_masks:
        return None
    
    # Start with zeros
    combined = np.zeros_like(valid_masks[0], dtype=np.float32)
    
    # OR all masks together
    for mask in valid_masks:
        combined = np.maximum(combined, mask.astype(np.float32))
    
    return (combined > 0).astype(np.uint8) * 255


# ============== Video Matting Functions ==============

def apply_mask_to_frame(frame, mask, background_color):
    """Apply mask to frame: extract foreground and composite on colored background."""
    if len(mask.shape) == 2:
        alpha = mask.astype(np.float32)
    else:
        alpha = mask[:, :, 0].astype(np.float32)
    
    if alpha.max() > 1:
        alpha = alpha / 255.0
    
    alpha_3d = np.stack([alpha, alpha, alpha], axis=-1)
    
    background = np.zeros_like(frame)
    background[:, :] = background_color
    
    composite = (frame.astype(np.float32) * alpha_3d + 
                 background.astype(np.float32) * (1 - alpha_3d))
    composite = np.clip(composite, 0, 255).astype(np.uint8)
    
    alpha_uint8 = (alpha * 255).astype(np.uint8)
    alpha_rgb = np.stack([alpha_uint8, alpha_uint8, alpha_uint8], axis=-1)
    
    return composite, alpha_rgb


def process_video_matting(video_path, confirmed_masks, all_objects_points, background_type, progress=gr.Progress()):
    """Process video with matting using SAM2 for multiple objects."""
    if video_path is None:
        return None, None, "Please upload a video"
    
    if not confirmed_masks or all(m is None for m in confirmed_masks):
        return None, None, "Please add at least one object to the mask"
    
    import cv2
    
    bg_colors = {
        "Green": (0, 177, 64),
        "Blue": (0, 71, 171),
        "Red": (220, 53, 69),
        "White": (255, 255, 255),
        "Black": (0, 0, 0),
    }
    bg_color = bg_colors.get(background_type, (0, 177, 64))
    
    progress(0, desc="Initializing...")
    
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
    
    # Combine reference masks
    combined_reference = combine_masks(confirmed_masks)
    if combined_reference is None:
        return None, None, "No valid masks to process"
    
    # Resize if needed
    if combined_reference.shape[:2] != (height, width):
        combined_reference = cv2.resize(combined_reference, (width, height), interpolation=cv2.INTER_NEAREST)
    
    progress(0.1, desc="Processing frames...")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if frame_idx == 0:
            current_mask = combined_reference
        else:
            # Re-run SAM2 for each object and combine
            sam2_segmenter.set_image(frame_rgb)
            frame_masks = []
            
            for obj_points in all_objects_points:
                if obj_points:
                    point_coords = [(p[0], p[1]) for p in obj_points]
                    point_labels = [1 if p[2] else 0 for p in obj_points]
                    obj_mask = sam2_segmenter.predict(point_coords, point_labels)
                    if obj_mask is not None:
                        frame_masks.append(obj_mask)
            
            if frame_masks:
                current_mask = combine_masks(frame_masks)
                if current_mask is not None and current_mask.shape[:2] != (height, width):
                    current_mask = cv2.resize(current_mask, (width, height), interpolation=cv2.INTER_NEAREST)
            else:
                current_mask = combined_reference
        
        if current_mask is None:
            current_mask = combined_reference
        
        composite, alpha_frame = apply_mask_to_frame(frame_rgb, current_mask, bg_color)
        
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
        f"Matting complete: {frame_idx} frames, {len([m for m in confirmed_masks if m is not None])} objects"
    )


# ============== Processing Functions ==============

def get_video_info(video_path):
    """Get video information and reset all states."""
    if video_path is None:
        return (gr.update(maximum=100, value=0), None, [], None, [], [], 
                None, "No video uploaded")
    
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
            [],      # current_points
            None,    # current_mask
            [],      # confirmed_masks
            [],      # all_objects_points
            None,    # combined_mask_output
            f"Loaded: {total_frames} frames, {fps:.1f} fps, {duration:.1f}s"
        )
    except Exception as e:
        return (gr.update(maximum=100, value=0), None, [], None, [], [], 
                None, f"Error: {str(e)}")


def extract_frame(video_path, frame_number, confirmed_masks):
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
            
            # Keep confirmed masks but reset current points
            return (
                frame_rgb,
                [],      # Reset current points
                None,    # Reset current mask
                f"Frame {int(frame_number)}/{total_frames} ({timestamp:.2f}s) | {len([m for m in confirmed_masks if m is not None])} objects confirmed"
            )
        return None, [], None, "Failed to read frame"
    except Exception as e:
        return None, [], None, f"Error: {str(e)}"


def add_point_and_segment(original_image, current_points, confirmed_masks, click_mode, evt: gr.SelectData):
    """Add a point and run SAM2 segmentation for current object."""
    if original_image is None:
        return None, current_points, None, "No image to click on"
    
    x, y = evt.index[0], evt.index[1]
    is_positive = (click_mode == "Positive (include)")
    
    new_points = current_points + [(x, y, is_positive)]
    
    all_points = [(p[0], p[1]) for p in new_points]
    all_labels = [1 if p[2] else 0 for p in new_points]
    
    sam2_segmenter.set_image(original_image)
    current_mask = sam2_segmenter.predict(all_points, all_labels)
    
    viz = create_visualization(original_image, confirmed_masks, new_points, current_mask)
    
    pos_count = sum(1 for p in new_points if p[2])
    neg_count = len(new_points) - pos_count
    obj_count = len([m for m in confirmed_masks if m is not None])
    
    return viz, new_points, current_mask, f"Current: {pos_count}+, {neg_count}- | Confirmed objects: {obj_count}"


def add_object_to_mask(original_image, current_points, current_mask, confirmed_masks, all_objects_points):
    """Add current selection as a new object to the combined mask."""
    if current_mask is None:
        return (None, [], None, confirmed_masks, all_objects_points, None, 
                "No current selection to add")
    
    # Add current mask and points to confirmed lists
    new_confirmed_masks = confirmed_masks + [current_mask.copy()]
    new_all_points = all_objects_points + [current_points.copy()]
    
    # Create combined mask for preview
    combined = combine_masks(new_confirmed_masks)
    combined_image = Image.fromarray(combined) if combined is not None else None
    
    # Reset current selection, show confirmed masks
    viz = create_visualization(original_image, new_confirmed_masks, [], None)
    
    return (viz, [], None, new_confirmed_masks, new_all_points, combined_image,
            f"Object {len(new_confirmed_masks)} added | Total: {len(new_confirmed_masks)} objects")


def remove_last_object(original_image, confirmed_masks, all_objects_points):
    """Remove the last confirmed object."""
    if not confirmed_masks:
        return None, [], [], None, "No objects to remove"
    
    new_confirmed_masks = confirmed_masks[:-1]
    new_all_points = all_objects_points[:-1] if all_objects_points else []
    
    combined = combine_masks(new_confirmed_masks)
    combined_image = Image.fromarray(combined) if combined is not None else None
    
    viz = create_visualization(original_image, new_confirmed_masks, [], None)
    
    remaining = len(new_confirmed_masks)
    return viz, new_confirmed_masks, new_all_points, combined_image, f"Object removed | Remaining: {remaining} objects"


def clear_current(original_image, confirmed_masks):
    """Clear current points but keep confirmed objects."""
    viz = create_visualization(original_image, confirmed_masks, [], None)
    return viz, [], None, f"Current selection cleared | Confirmed: {len([m for m in confirmed_masks if m is not None])} objects"


def clear_all(original_image):
    """Clear everything - all objects and current selection."""
    return original_image, [], None, [], [], None, "All cleared"


def undo_point(original_image, current_points, confirmed_masks):
    """Remove the last point from current selection."""
    if not current_points:
        viz = create_visualization(original_image, confirmed_masks, [], None)
        return viz, [], None, "No points to undo"
    
    new_points = current_points[:-1]
    
    if not new_points:
        viz = create_visualization(original_image, confirmed_masks, [], None)
        return viz, [], None, "All current points removed"
    
    all_points = [(p[0], p[1]) for p in new_points]
    all_labels = [1 if p[2] else 0 for p in new_points]
    
    sam2_segmenter.set_image(original_image)
    current_mask = sam2_segmenter.predict(all_points, all_labels)
    
    viz = create_visualization(original_image, confirmed_masks, new_points, current_mask)
    
    return viz, new_points, current_mask, f"Point removed | Current points: {len(new_points)}"


# ============== Gradio Interface ==============

def create_app():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="MatEverything") as app:
        
        # State
        original_frame = gr.State(None)
        current_points = gr.State([])
        current_mask = gr.State(None)
        confirmed_masks = gr.State([])
        all_objects_points = gr.State([])
        
        gr.HTML(DESCRIPTION)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload Video")
                input_video = gr.Video(label="Input Video", height=200)
                
                gr.Markdown("### 2. Select Frame")
                frame_slider = gr.Slider(minimum=0, maximum=100, value=0, step=1, label="Frame")
                
                gr.Markdown("### 3. Segment Objects")
                click_mode = gr.Radio(
                    choices=["Positive (include)", "Negative (exclude)"],
                    value="Positive (include)",
                    label="Click Mode",
                )
                
                with gr.Row():
                    undo_btn = gr.Button("Undo Point", variant="secondary", size="sm")
                    clear_current_btn = gr.Button("Clear Current", variant="secondary", size="sm")
                
                annotated_frame = gr.Image(
                    label="Click to segment - then Add Object",
                    type="pil",
                    height=320,
                    interactive=True,
                )
                
                with gr.Row():
                    add_object_btn = gr.Button("+ Add Object to Mask", variant="primary", size="lg")
                
                with gr.Row():
                    remove_last_btn = gr.Button("Remove Last Object", variant="secondary", size="sm")
                    clear_all_btn = gr.Button("Clear All", variant="stop", size="sm")
            
            with gr.Column(scale=1):
                gr.Markdown("### 4. Combined Mask")
                combined_mask_output = gr.Image(label="Final Mask (all objects)", type="pil", height=180)
                
                gr.Markdown("### 5. Run Matting")
                background_type = gr.Dropdown(
                    choices=["Green", "Blue", "Red", "White", "Black"],
                    value="Green",
                    label="Background",
                )
                
                process_btn = gr.Button("Run Video Matting", variant="primary", size="lg")
                
                status_text = gr.Textbox(label="Status", interactive=False, placeholder="Upload a video...")
                
                with gr.Tabs():
                    with gr.TabItem("Foreground"):
                        foreground_video = gr.Video(label="Foreground", height=200)
                    with gr.TabItem("Alpha"):
                        alpha_video = gr.Video(label="Alpha Matte", height=200)
                
                gr.Markdown("""
                <div style="padding: 12px; background: rgba(102, 126, 234, 0.1); border-radius: 12px; margin-top: 10px;">
                    <p style="margin: 0; font-size: 0.85em; color: #666;">
                        <strong>Multi-object workflow:</strong><br/>
                        1. Click to segment first object<br/>
                        2. Click <strong>+ Add Object</strong><br/>
                        3. Click to segment next object<br/>
                        4. Repeat until all objects added<br/>
                        5. Run matting
                    </p>
                </div>
                """)
        
        # Event Handlers
        input_video.change(
            fn=get_video_info,
            inputs=[input_video],
            outputs=[frame_slider, original_frame, current_points, current_mask, 
                    confirmed_masks, all_objects_points, combined_mask_output, status_text],
        ).then(
            fn=lambda img: img,
            inputs=[original_frame],
            outputs=[annotated_frame],
        )
        
        frame_slider.release(
            fn=extract_frame,
            inputs=[input_video, frame_slider, confirmed_masks],
            outputs=[original_frame, current_points, current_mask, status_text],
        ).then(
            fn=create_visualization,
            inputs=[original_frame, confirmed_masks, current_points, current_mask],
            outputs=[annotated_frame],
        )
        
        annotated_frame.select(
            fn=add_point_and_segment,
            inputs=[original_frame, current_points, confirmed_masks, click_mode],
            outputs=[annotated_frame, current_points, current_mask, status_text],
        )
        
        add_object_btn.click(
            fn=add_object_to_mask,
            inputs=[original_frame, current_points, current_mask, confirmed_masks, all_objects_points],
            outputs=[annotated_frame, current_points, current_mask, confirmed_masks, 
                    all_objects_points, combined_mask_output, status_text],
        )
        
        remove_last_btn.click(
            fn=remove_last_object,
            inputs=[original_frame, confirmed_masks, all_objects_points],
            outputs=[annotated_frame, confirmed_masks, all_objects_points, combined_mask_output, status_text],
        )
        
        undo_btn.click(
            fn=undo_point,
            inputs=[original_frame, current_points, confirmed_masks],
            outputs=[annotated_frame, current_points, current_mask, status_text],
        )
        
        clear_current_btn.click(
            fn=clear_current,
            inputs=[original_frame, confirmed_masks],
            outputs=[annotated_frame, current_points, current_mask, status_text],
        )
        
        clear_all_btn.click(
            fn=clear_all,
            inputs=[original_frame],
            outputs=[annotated_frame, current_points, current_mask, confirmed_masks, 
                    all_objects_points, combined_mask_output, status_text],
        )
        
        process_btn.click(
            fn=process_video_matting,
            inputs=[input_video, confirmed_masks, all_objects_points, background_type],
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
