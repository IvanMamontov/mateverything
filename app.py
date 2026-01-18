"""
MatEverything - Interactive Video Matting
Click-based mask creation for video matting, inspired by MatAnyone.
"""

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

# ============== Configuration ==============
DESCRIPTION = """
<div style="text-align: center; max-width: 800px; margin: 0 auto;">
    <h1 style="font-weight: 900; margin-bottom: 10px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
        MatEverything
    </h1>
    <p style="font-size: 1.1em; color: #555; margin-bottom: 20px;">
        Upload video, click to create masks, and extract foreground with alpha matte.
    </p>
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

.positive-btn {
    background: var(--positive-color) !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.negative-btn {
    background: var(--negative-color) !important;
    border: none !important;
    border-radius: 8px !important;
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

# Point marker settings
POSITIVE_COLOR = (34, 197, 94)  # Green
NEGATIVE_COLOR = (239, 68, 68)  # Red
POINT_RADIUS = 8

# ============== Processing Functions ==============

def get_video_info(video_path):
    """Get video information and update the frame slider."""
    if video_path is None:
        return gr.update(maximum=100, value=0), None, [], "No video uploaded"
    
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        # Extract first frame
        ret, frame = cap.read()
        cap.release()
        
        first_frame = None
        if ret:
            first_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        return (
            gr.update(maximum=max(1, total_frames - 1), value=0),
            first_frame,
            [],  # Reset points
            f"Loaded: {total_frames} frames, {fps:.1f} fps, {duration:.1f}s"
        )
    except Exception as e:
        return gr.update(maximum=100, value=0), None, [], f"Error: {str(e)}"


def extract_frame(video_path, frame_number):
    """Extract a specific frame from the video."""
    if video_path is None:
        return None, [], "No video uploaded"
    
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
            return (
                frame_rgb,
                [],  # Reset points when frame changes
                f"Frame {int(frame_number)}/{total_frames} ({timestamp:.2f}s)"
            )
        return None, [], "Failed to read frame"
    except Exception as e:
        return None, [], f"Error: {str(e)}"


def draw_points_on_image(image, points):
    """Draw positive and negative points on the image."""
    if image is None:
        return None
    
    img_copy = image.copy()
    draw = ImageDraw.Draw(img_copy)
    
    for point in points:
        x, y, is_positive = point
        color = POSITIVE_COLOR if is_positive else NEGATIVE_COLOR
        
        # Draw circle
        draw.ellipse(
            [x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS],
            fill=color,
            outline=(255, 255, 255),
            width=2
        )
        
        # Draw + or - symbol
        symbol_color = (255, 255, 255)
        if is_positive:
            # Draw +
            draw.line([(x - 4, y), (x + 4, y)], fill=symbol_color, width=2)
            draw.line([(x, y - 4), (x, y + 4)], fill=symbol_color, width=2)
        else:
            # Draw -
            draw.line([(x - 4, y), (x + 4, y)], fill=symbol_color, width=2)
    
    return img_copy


def add_point(original_image, points, click_mode, evt: gr.SelectData):
    """Add a point when user clicks on the image."""
    if original_image is None:
        return None, points, "No image to click on"
    
    x, y = evt.index[0], evt.index[1]
    is_positive = (click_mode == "Positive (include)")
    
    # Add new point
    new_points = points + [(x, y, is_positive)]
    
    # Draw all points on the image
    annotated = draw_points_on_image(original_image, new_points)
    
    pos_count = sum(1 for p in new_points if p[2])
    neg_count = len(new_points) - pos_count
    
    return annotated, new_points, f"Points: {pos_count} positive, {neg_count} negative"


def clear_points(original_image):
    """Clear all points."""
    return original_image, [], "Points cleared"


def undo_point(original_image, points):
    """Remove the last point."""
    if not points:
        return original_image, [], "No points to undo"
    
    new_points = points[:-1]
    annotated = draw_points_on_image(original_image, new_points) if new_points else original_image
    
    pos_count = sum(1 for p in new_points if p[2])
    neg_count = len(new_points) - pos_count
    
    return annotated, new_points, f"Points: {pos_count} positive, {neg_count} negative"


def generate_mask(original_image, points):
    """
    Generate mask from points.
    This is a placeholder - integrate with SAM/SAM2 for production.
    """
    if original_image is None:
        return None, "No image available"
    
    if not points:
        return None, "Add points to generate mask"
    
    # Get image dimensions
    width, height = original_image.size
    
    # Create mask (placeholder: simple circular regions around positive points)
    # In production, replace with SAM inference
    mask = np.zeros((height, width), dtype=np.uint8)
    
    positive_points = [(p[0], p[1]) for p in points if p[2]]
    negative_points = [(p[0], p[1]) for p in points if not p[2]]
    
    if not positive_points:
        return None, "Add at least one positive point"
    
    # Simple placeholder mask generation
    # Creates a convex region around positive points
    y_coords, x_coords = np.ogrid[:height, :width]
    
    for px, py in positive_points:
        # Create circular region around each positive point
        dist = np.sqrt((x_coords - px)**2 + (y_coords - py)**2)
        mask[dist <= 100] = 255
    
    # Remove areas near negative points
    for nx, ny in negative_points:
        dist = np.sqrt((x_coords - nx)**2 + (y_coords - ny)**2)
        mask[dist <= 50] = 0
    
    mask_image = Image.fromarray(mask)
    
    return mask_image, f"Mask generated from {len(positive_points)} positive, {len(negative_points)} negative points"


def process_video(video_path, mask_image, reference_frame, progress=gr.Progress()):
    """
    Process video with the given mask for matting.
    Placeholder - integrate with MatAnyone model for production.
    """
    if video_path is None:
        return None, None, "Please upload a video"
    
    if mask_image is None:
        return None, None, "Please generate a mask first"
    
    progress(0, desc="Initializing...")
    
    import time
    import cv2
    
    # Get video properties
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    steps = [
        "Loading model...",
        "Processing frames...",
        "Generating alpha matte...",
        "Compositing foreground...",
        "Encoding output..."
    ]
    
    for i, step in enumerate(steps):
        progress((i + 1) / len(steps), desc=step)
        time.sleep(0.3)
    
    # Placeholder: return original video
    # In production, replace with actual matting output
    return (
        video_path,  # Foreground video
        video_path,  # Alpha video
        f"Processing complete: {total_frames} frames at {width}x{height}"
    )


# ============== Gradio Interface ==============

def create_app():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="MatEverything") as app:
        
        # State variables
        original_frame = gr.State(None)  # Store original frame without points
        points_state = gr.State([])  # Store list of (x, y, is_positive)
        
        gr.HTML(DESCRIPTION)
        
        with gr.Row():
            # Left Column - Input & Annotation
            with gr.Column(scale=1):
                gr.Markdown("### Step 1: Upload Video")
                input_video = gr.Video(
                    label="Input Video",
                    height=280,
                )
                
                gr.Markdown("### Step 2: Select Frame")
                frame_slider = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=0,
                    step=1,
                    label="Frame",
                    info="Select reference frame for mask creation"
                )
                
                gr.Markdown("### Step 3: Click to Add Points")
                with gr.Row():
                    click_mode = gr.Radio(
                        choices=["Positive (include)", "Negative (exclude)"],
                        value="Positive (include)",
                        label="Click Mode",
                        scale=2
                    )
                
                with gr.Row():
                    undo_btn = gr.Button("Undo", variant="secondary", size="sm")
                    clear_btn = gr.Button("Clear All", variant="secondary", size="sm")
                
                annotated_frame = gr.Image(
                    label="Click on image to add points",
                    type="pil",
                    height=300,
                    interactive=True,
                )
                
                gr.Markdown("### Step 4: Generate Mask")
                generate_mask_btn = gr.Button(
                    "Generate Mask from Points",
                    variant="primary",
                )
                
                mask_output = gr.Image(
                    label="Generated Mask",
                    type="pil",
                    height=200,
                )
            
            # Right Column - Processing & Output
            with gr.Column(scale=1):
                gr.Markdown("### Step 5: Run Video Matting")
                process_btn = gr.Button(
                    "Process Video",
                    variant="primary",
                    size="lg",
                )
                
                status_text = gr.Textbox(
                    label="Status",
                    interactive=False,
                    placeholder="Upload a video to begin...",
                )
                
                gr.Markdown("### Output")
                with gr.Tabs():
                    with gr.TabItem("Foreground"):
                        foreground_video = gr.Video(
                            label="Foreground Output",
                            height=280,
                        )
                    with gr.TabItem("Alpha Matte"):
                        alpha_video = gr.Video(
                            label="Alpha Matte Output",
                            height=280,
                        )
                
                gr.Markdown("""
                <div style="padding: 16px; background: rgba(102, 126, 234, 0.1); border-radius: 12px; margin-top: 20px;">
                    <p style="margin: 0; font-size: 0.9em; color: #666;">
                        <strong>Instructions:</strong><br/>
                        1. Upload a video<br/>
                        2. Select the reference frame<br/>
                        3. Click to add positive points (what to keep)<br/>
                        4. Optionally add negative points (what to remove)<br/>
                        5. Generate mask and process video
                    </p>
                </div>
                """)
        
        # ============== Event Handlers ==============
        
        # Video upload - initialize
        input_video.change(
            fn=get_video_info,
            inputs=[input_video],
            outputs=[frame_slider, original_frame, points_state, status_text],
        ).then(
            fn=lambda img: img,
            inputs=[original_frame],
            outputs=[annotated_frame],
        )
        
        # Frame slider - extract frame
        frame_slider.release(
            fn=extract_frame,
            inputs=[input_video, frame_slider],
            outputs=[original_frame, points_state, status_text],
        ).then(
            fn=lambda img: img,
            inputs=[original_frame],
            outputs=[annotated_frame],
        )
        
        # Click on image - add point
        annotated_frame.select(
            fn=add_point,
            inputs=[original_frame, points_state, click_mode],
            outputs=[annotated_frame, points_state, status_text],
        )
        
        # Undo button
        undo_btn.click(
            fn=undo_point,
            inputs=[original_frame, points_state],
            outputs=[annotated_frame, points_state, status_text],
        )
        
        # Clear button
        clear_btn.click(
            fn=clear_points,
            inputs=[original_frame],
            outputs=[annotated_frame, points_state, status_text],
        )
        
        # Generate mask
        generate_mask_btn.click(
            fn=generate_mask,
            inputs=[original_frame, points_state],
            outputs=[mask_output, status_text],
        )
        
        # Process video
        process_btn.click(
            fn=process_video,
            inputs=[input_video, mask_output, original_frame],
            outputs=[foreground_video, alpha_video, status_text],
        )
    
    return app


# ============== Main Entry Point ==============

if __name__ == "__main__":
    Path("inputs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=THEME,
    )
