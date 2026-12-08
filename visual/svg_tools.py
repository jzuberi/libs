from IPython.display import SVG, display, Image as IPImage
import xml.etree.ElementTree as ET
from pathlib import Path
import re

import numpy as np
from PIL import Image
from skimage import measure
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter, zoom
import cairosvg
import os


import upscale_creative
import slides


from pathlib import Path
from PIL import Image


def gen_image_with_background(
    title,
    subtitle,
    fpath_svg_foreground,
    fpath_png_background,
    dpath_thumb,
    canvas_size,
    scale,
    theme,
    blend_weight=0.6,
):
    dpath_thumb = Path(dpath_thumb)
    dpath_thumb.mkdir(parents=True, exist_ok=True)

    fpath_thumb0 = dpath_thumb / "thumb_0.png"
    fpath_thumb_final = dpath_thumb / "thumb_final.png"

    if not Path(fpath_svg_foreground).exists():
        raise FileNotFoundError(
            f"Foreground SVG not found: {fpath_svg_foreground}"
        )

    if not Path(fpath_png_background).exists():
        raise FileNotFoundError(
            f"Background image not found: {fpath_png_background}"
        )

    if not (0.0 <= blend_weight <= 1.0):
        raise ValueError(
            f"blend_weight must be between 0 and 1, got {blend_weight}"
        )

    layout_thumb = gen_layout_thumb(
        title=title,
        subtitle=subtitle,
        svg_path=fpath_svg_foreground,
        theme=theme,
    )

    slide = slides.SlideRenderer(
        layout_thumb,
        canvas_size,
        scale=scale,
    )

    slide.render(str(fpath_thumb0))

    if not fpath_thumb0.exists():
        raise RuntimeError(
            f"Slide render completed but output file was not created: {fpath_thumb0}"
        )

    apply_slide_background(
        str(fpath_thumb0),
        fpath_png_background,
        str(fpath_thumb_final),
        target_color=theme["background_color"],
        blend_weight=blend_weight,
        resize_method="fill",
    )

    if not fpath_thumb_final.exists():
        raise RuntimeError(
            f"Background application completed but output file was not created: {fpath_thumb_final}"
        )

    expected_size = tuple(canvas_size)

    with Image.open(fpath_thumb_final) as img:
        actual_size = img.size

    if actual_size != expected_size:
        raise RuntimeError(
            f"Thumbnail dimensions mismatch. "
            f"Expected={expected_size}, Actual={actual_size}, "
            f"Output={fpath_thumb_final}"
        )

    return str(fpath_thumb_final)


def gen_layout_thumb(
    title,
    subtitle,
    svg_path,
    theme,
):
    """
    Generate a poetry-reading intro slide layout using a named color theme.
    """

    # Base blocks that always appear
    blocks = [
        {
            "type": "text", 
            "text": "H",
            "font": "courier_bold", 
            "size": 1, 
            "min_size": 1, 
            "gap_after": 30, 
            "color": theme["background_color"]
        },
    ]

    # Continue with the rest of the blocks
    if title is not None:
        blocks.extend([
            {
                "type": "text",
                "text": title,
                "font": "georgia_bold",
                "size": 13,
                "min_size": 13,
                "line_gap": 2,
                "color": theme["title_color"],
                "gap_after": 5, 
            },
        ])

    if subtitle is not None:
        blocks.extend([
            {
                "type": "text",
                "text": subtitle,
                "font": "courier_bold",
                "size": 7,
                "min_size": 7,
                "line_gap": 2,
                "color": theme["default_text_color"],
                "gap_after": 15, 
            },
        ])

    # Conditionally add the SVG block
    if svg_path is not None:
        blocks.append(
            {
                "type": "svg",
                "path": str(svg_path),
                "scale": 0.25,
                "gap_after": 40,
            }
        )

    layout = {
        "background_color": theme["background_color"],
        "default_text_color": theme["default_text_color"],
        "padding": 10,
        "fonts": {
            "courier": "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "courier_bold": "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
            "georgia_bold": "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "cochin": "/System/Library/Fonts/Supplemental/Cochin.ttc",
            "cochin_bold": "/System/Library/Fonts/Supplemental/Cochin.ttc",
            "athelas": "/System/Library/Fonts/Supplemental/Athelas.ttc",
        },
        "blocks": blocks,
    }

    return layout






def apply_slide_background(
    foreground_path, 
    background_path, 
    output_path, 
    target_color=(0, 0, 0), 
    blend_weight=0.7, 
    resize_method="fill", 
    distance_threshold=45.0, 
    transition_width=25.0
    ):
    """
    Combines a solid-color foreground slide with a background image using an enhanced
    adjustable fuzzy threshold mask to clean up edge artifacts and anti-aliasing weirdness.
    
    :param distance_threshold: Fuzzy matching radius (0 to 441). Increase if background color bleed remains.
    :param transition_width: Anti-aliasing fallback width. Higher numbers smooth out rough edge borders.
    """
    # 1. Open foreground and convert to standard RGB
    fg_img = Image.open(foreground_path).convert("RGB")
    fg_w, fg_h = fg_img.size
    fg_arr = np.array(fg_img, dtype=float)

    # 2. Inspect original background image dimensions
    bg_img_temp = Image.open(background_path)
    bg_w, bg_h = bg_img_temp.size
    bg_img_temp.close()

    temp_upscaled_path = "temp_upscaled_bg.png"
    used_upscale = False

    # Determine if upscaling is necessary
    if bg_w < fg_w or bg_h < fg_h:
        print(f"[apply_slide_background] Upscaling background via FFmpeg Lanczos...")
        if resize_method == "stretch":
            upscale_creative.upscale_image(background_path, temp_upscaled_path, width=fg_w, height=fg_h)
        else:  # "fill" / center crop prep
            scale = max(fg_w / bg_w, fg_h / bg_h)
            target_w = int(bg_w * scale)
            target_h = int(bg_h * scale)
            upscale_creative.upscale_image(background_path, temp_upscaled_path, width=target_w, height=target_h)
            
        bg_img = Image.open(temp_upscaled_path).convert("RGB")
        bg_w, bg_h = bg_img.size
        used_upscale = True
    else:
        bg_img = Image.open(background_path).convert("RGB")

    # 3. Process final positioning constraints
    if resize_method == "stretch":
        if used_upscale:
            bg_resized = bg_img
        else:
            bg_resized = bg_img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
    else:  # "fill" / center crop
        if used_upscale:
            start_x = (bg_w - fg_w) // 2
            start_y = (bg_h - fg_h) // 2
            bg_resized = bg_img.crop((start_x, start_y, start_x + fg_w, start_y + fg_h))
        else:
            scale = max(fg_w / bg_w, fg_h / bg_h)
            new_w, new_h = int(bg_w * scale), int(bg_h * scale)
            bg_scaled = bg_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            start_x = (new_w - fg_w) // 2
            start_y = (new_h - fg_h) // 2
            bg_resized = bg_scaled.crop((start_x, start_y, start_x + fg_w, start_y + fg_h))
    
    bg_arr = np.array(bg_resized, dtype=float)

    # 4. Compute absolute Euclidean color distance map
    target_rgb = target_color[:3]
    target = np.array(target_rgb, dtype=float)
    color_distance = np.sqrt(np.sum((fg_arr - target) ** 2, axis=2))
    
    # --- ENHANCED FUZZY MASKING LOGIC ---
    # Calculates a smooth, non-aggressive alpha gradient based on color variance
    match_mask = 1.0 - (color_distance - distance_threshold) / transition_width
    match_mask = np.clip(match_mask, 0.0, 1.0) 
    
    # Smooth the transition edges using a Smoothstep cubic interpolation curve
    match_mask = match_mask * match_mask * (3.0 - 2.0 * match_mask)

    # 5. Integrate user blend weighting onto the background mask area
    alpha = match_mask * blend_weight
    alpha = np.expand_dims(alpha, axis=2) 

    # 6. Blend the layers non-destructively (Linear Interpolation LERP)
    final_arr = (bg_arr * alpha) + (fg_arr * (1.0 - alpha))
    final_arr = np.clip(final_arr, 0, 255).astype(np.uint8)

    # 7. Output final merged asset
    final_slide = Image.fromarray(final_arr)
    final_slide.save(output_path, "PNG")
    
    # Clean up the temporary high-res background file if it was created
    if used_upscale and os.path.exists(temp_upscaled_path):
        bg_img.close()
        os.remove(temp_upscaled_path)
        
    print(f"Successfully processed slide via apply_slide_background: {output_path} (Weight: {blend_weight})")

    return(output_path)


def darken_poles_png(
    input_png,
    output_png,
    edge_darkness=0.5,
):
    """
    edge_darkness:
        1.0 = no darkening
        0.5 = edges are 50% as bright
        0.0 = edges become black
    """

    img = Image.open(input_png).convert("RGBA")
    arr = np.asarray(img).astype(np.float32)

    h, w = arr.shape[:2]

    # y ranges from -1 at top to +1 at bottom
    y = np.linspace(-1, 1, h)

    # 0 in center, 1 at top/bottom
    dist = np.abs(y)

    # brightness mask:
    # 1.0 in center
    # edge_darkness at edges
    mask = edge_darkness + (1 - edge_darkness) * (1 - dist)

    # make mask shape (h, 1)
    mask = mask[:, None]

    # apply only to RGB, preserve alpha
    arr[..., :3] *= mask[..., None]

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    Image.fromarray(arr).save(output_png)

    return(output_png)


def view_png(filename, max_display_dim=800):
    with Image.open(filename) as img:
        width, height = img.size

    scale = min(
        max_display_dim / width,
        max_display_dim / height,
        1.0,  # don't upscale
    )

    display_width = int(width * scale)

    display(IPImage(filename=filename, width=display_width))

    
def crop_image_ratio(input_path, output_path, remove_ratio=0.10):
    """
    Crops an image from the center outward by removing a specific ratio of its dimensions,
    while maintaining the original aspect ratio perfectly.
    
    :param input_path: Path to the source image file.
    :param output_path: Where to save the cropped image file.
    :param remove_ratio: Float between 0.0 and 1.0. The total ratio of length/width to cut from edges.
                         e.g., 0.10 removes 5% from left, 5% from right, 5% top, 5% bottom.
    """
    # 1. Open image and get raw dimensions
    img = Image.open(input_path)
    w, h = img.size

    # 2. Calculate the safe scale factor based on ratio input
    # Clamp input between 0.0 and 0.99 to prevent zero-size canvas crashes
    remove_ratio = max(0.0, min(0.99, remove_ratio))
    keep_factor = 1.0 - remove_ratio

    # 3. Compute new dimensions preserving the exact aspect ratio
    new_w = int(w * keep_factor)
    new_h = int(h * keep_factor)

    # 4. Locate the exact center coordinate bounds
    start_x = (w - new_w) // 2
    start_y = (h - new_h) // 2
    end_x = start_x + new_w
    end_y = start_y + new_h

    # 5. Perform the center crop slice
    cropped_img = img.crop((start_x, start_y, end_x, end_y))

    # 6. Output and save the file
    cropped_img.save(output_path, "PNG")
    print(f"Successfully center cropped image: {output_path} (Removed Ratio: {remove_ratio}, New Resolution: {new_w}x{new_h})")
    
    return cropped_img

def img_downscale(input_path, output_path, target_w = 288, target_h = 288):
    
    """
    Downscale (or upscale) input_path so it matches the exact
    width/height of reference_path, and save to output_path.
    """

    img = Image.open(input_path)

    # Resize using high-quality downscaling

    img_resized = img.resize((target_w, target_h), Image.LANCZOS)

    # Save
    img_resized.save(output_path)

    return img_resized

# ------------------------------------------------------------
# Utility: sample average color inside a polygon
# ------------------------------------------------------------
def _sample_color(arr, poly_pts, w, h):
    
    xs = poly_pts[:, 0]
    ys = poly_pts[:, 1]

    min_x = max(int(np.floor(xs.min())), 0)
    max_x = min(int(np.ceil(xs.max())), w)
    min_y = max(int(np.floor(ys.min())), 0)
    max_y = min(int(np.ceil(ys.max())), h)

    if min_x >= max_x or min_y >= max_y:
        return (0, 0, 0)

    gx, gy = np.meshgrid(np.arange(min_x, max_x), np.arange(min_y, max_y))
    pts = np.vstack((gx.ravel(), gy.ravel())).T

    path = MPath(poly_pts)
    inside = path.contains_points(pts).reshape(gy.shape)

    region = arr[min_y:max_y, min_x:max_x]
    region = region[inside]

    if region.size == 0:
        return (0, 0, 0)

    return tuple(int(c) for c in region[:, :3].mean(axis=0).astype(int))


# ------------------------------------------------------------
# Main vectorizer
# ------------------------------------------------------------
def auto_vectorize_high_res_morphological(
    png_path,
    n_colors=24,
    target_size=512,
    alpha_threshold=30,
    viewbox_size=72.0,
    upsample_factor=8,
    blur_radius=7.5,
    expansion_pixels=0.0
):
    """
    Modernized high‑fidelity vectorizer with:
    - clean structure
    - modular helpers
    - perfect centering of final geometry
    - identical contour logic to your original version
    """

    # ------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------
    base_path, _ = os.path.splitext(png_path)
    svg_out_path = base_path + ".svg"
    png_out_path = base_path + "_preview.png"

    # ------------------------------------------------------------
    # Load + pad image
    # ------------------------------------------------------------
    img = Image.open(png_path).convert("RGBA")
    padding = 2
    padded_img = Image.new(
        "RGBA",
        (img.width + 2 * padding, img.height + 2 * padding),
        (0, 0, 0, 0)
    )
    padded_img.paste(img, (padding, padding))

    arr = np.array(padded_img)
    h, w = arr.shape[:2]
    total_area = w * h

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    opaque_mask = alpha >= alpha_threshold

    # ------------------------------------------------------------
    # Adaptive polygon simplification tolerance
    # ------------------------------------------------------------
    base_dim = max(img.width, img.height)
    if base_dim <= 64:
        adaptive_tolerance = 0.12
    elif base_dim <= 128:
        adaptive_tolerance = 0.22
    else:
        adaptive_tolerance = 0.38

    # ------------------------------------------------------------
    # Color quantization
    # ------------------------------------------------------------
    flat = Image.fromarray(rgb).quantize(
        colors=n_colors, method=Image.MEDIANCUT, dither=Image.NONE
    )
    flat_rgb = np.array(flat.convert("RGB"))

    unique_colors = np.unique(flat_rgb[opaque_mask], axis=0)
    colors = [tuple(c) for c in unique_colors]

    # ------------------------------------------------------------
    # Scaling factors into viewBox coordinates
    # ------------------------------------------------------------
    sx = viewbox_size / (w * upsample_factor)
    sy = viewbox_size / (h * upsample_factor)

    all_shapes = []

    # ------------------------------------------------------------
    # Process each quantized color layer
    # ------------------------------------------------------------
    for color in colors:
        mask = (flat_rgb == np.array(color)).all(axis=-1) & opaque_mask
        if not mask.any():
            continue

        # Adaptive blur based on layer footprint
        mass_ratio = np.sum(mask) / total_area
        if mass_ratio < 0.02:
            color_blur = 5.5
        elif mass_ratio < 0.08:
            color_blur = 7.0
        else:
            color_blur = 12.5

        # Upsample + blur
        high_res = zoom(mask.astype(float), order=1, zoom=upsample_factor)
        smoothed = gaussian_filter(high_res, sigma=color_blur)

        # Extract contours
        contours = measure.find_contours(smoothed, 0.5)

        for contour in contours:
            simplified = measure.approximate_polygon(contour, tolerance=adaptive_tolerance)
            pts = np.array([(x, y) for y, x in simplified], dtype=float)
            if len(pts) < 3:
                continue

            # Area threshold
            xs, ys = pts[:, 0], pts[:, 1]
            area = 0.5 * np.abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
            if area < 4 * (upsample_factor ** 2):
                continue

            # Scale into viewBox
            pts_scaled = pts.copy()
            pts_scaled[:, 0] *= sx
            pts_scaled[:, 1] *= sy

            # Sample color from original resolution
            pts_orig = pts / upsample_factor
            fill = _sample_color(arr, pts_orig, w, h)

            all_shapes.append({
                "area": float(area),
                "points": pts_scaled,
                "color": fill
            })

    # ------------------------------------------------------------
    # Sort shapes by area (largest first)
    # ------------------------------------------------------------
    all_shapes.sort(key=lambda s: s["area"], reverse=True)

    # ------------------------------------------------------------
    # CENTERING LOGIC
    # ------------------------------------------------------------
    all_pts = np.vstack([s["points"] for s in all_shapes])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)

    shape_cx = (min_x + max_x) / 2
    shape_cy = (min_y + max_y) / 2

    vb_center = viewbox_size / 2
    dx = vb_center - shape_cx
    dy = vb_center - shape_cy

    for s in all_shapes:
        s["points"][:, 0] += dx
        s["points"][:, 1] += dy

    # ------------------------------------------------------------
    # Build SVG
    # ------------------------------------------------------------
    stroke_width = (viewbox_size / 72.0) * 0.14

    svg_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<?xml-stylesheet type="text/css" href="#style-injection"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{target_size}" height="{target_size}" '
        f'viewBox="0 0 {viewbox_size} {viewbox_size}">',
        '  <style id="style-injection">polygon { shape-rendering: geometricPrecision; }</style>'
    ]

    for s in all_shapes:
        color_hex = "{:02x}{:02x}{:02x}".format(*s["color"])
        pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in s["points"])
        svg_lines.append(
            f'  <polygon fill="#{color_hex}" stroke="#{color_hex}" '
            f'stroke-width="{stroke_width}" stroke-linejoin="round" '
            f'points="{pts_str}" />'
        )

    svg_lines.append("</svg>")

    with open(svg_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_lines))

    # ------------------------------------------------------------
    # PNG preview
    # ------------------------------------------------------------
    cairosvg.svg2png(url=svg_out_path, write_to=png_out_path)

    return(svg_out_path, png_out_path)


def dump_svg_info(path):
    tree = ET.parse(path)
    root = tree.getroot()

    print("width :", root.get("width"))
    print("height:", root.get("height"))
    print("viewBox:", root.get("viewBox"))



def view_svg(filename, max_display_dim=800):
    tree = ET.parse(filename)
    root = tree.getroot()

    viewbox = root.get("viewBox")

    if viewbox:
        _, _, vb_w, vb_h = map(float, viewbox.split())
        scale = min(max_display_dim / vb_w, max_display_dim / vb_h)

        root.set("width", str(int(vb_w * scale)))
        root.set("height", str(int(vb_h * scale)))

    display(SVG(data=ET.tostring(root, encoding="unicode")))


def _strip_namespace(tag: str) -> str:
    """
    Remove XML namespace from a tag name.
    """
    return tag.split("}")[-1]


def _parse_numeric(value, fallback=None):
    """
    Parse numeric SVG values such as:

        800
        800px
        12.5em
        100%

    Returns fallback if parsing fails.
    """
    if value is None:
        return fallback

    m = re.match(r"[-+]?\d*\.?\d+", str(value).strip())
    if not m:
        return fallback

    try:
        return float(m.group(0))
    except ValueError:
        return fallback


def get_svg_display_dimensions(filepath):
    """
    Return the dimensions the SVG declares for display.

    Priority:
        1. width / height attributes
        2. viewBox dimensions
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

    width = _parse_numeric(root.get("width"))
    height = _parse_numeric(root.get("height"))

    if width is not None and height is not None:
        return width, height

    viewbox = root.get("viewBox")
    if viewbox:
        parts = viewbox.replace(",", " ").split()

        if len(parts) == 4:
            _, _, w, h = map(float, parts)
            return w, h

    raise ValueError(f"Could not determine SVG dimensions: {filepath}")


def smart_resize_svg(
    filepath: str,
    new_width: int,
    new_height: int,
    all_white: bool = False,
) -> str:
    """
    Load an SVG file, resize it safely, optionally recolor everything white,
    and write a deterministic output file.
    """

    path = Path(filepath).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"SVG not found: {filepath}")

    tree = ET.parse(path)
    root = tree.getroot()

    if _strip_namespace(root.tag) != "svg":
        raise ValueError("File does not contain an <svg> root element")

    # Idempotency: the output filename is {stem}_{w}_{h}[_white]{ext}.
    # If the input already carries the suffix this call would append,
    # it is already resized to the requested size — return it unchanged
    # instead of appending the suffix again.
    expected_suffix = f"_{new_width}_{new_height}" + ("_white" if all_white else "")
    if path.stem.endswith(expected_suffix):
        return str(path)

    width_attr = root.get("width")

    height_attr = root.get("height")
    viewbox_attr = root.get("viewBox")

    # ------------------------------------------------------------
    # CASE 1: SVG already has a viewBox
    # ------------------------------------------------------------
    if viewbox_attr:

        root.set("width", str(new_width))
        root.set("height", str(new_height))

    # ------------------------------------------------------------
    # CASE 2: width/height but no viewBox
    # ------------------------------------------------------------
    elif width_attr and height_attr:

        original_width = _parse_numeric(width_attr, new_width)
        original_height = _parse_numeric(height_attr, new_height)

        root.set(
            "viewBox",
            f"0 0 {original_width:g} {original_height:g}"
        )

        root.set("width", str(new_width))
        root.set("height", str(new_height))

    # ------------------------------------------------------------
    # CASE 3: no width/height and no viewBox
    # ------------------------------------------------------------
    else:

        g = ET.Element(
            "g",
            {"transform": f"scale({new_width}, {new_height})"}
        )

        for child in list(root):
            g.append(child)
            root.remove(child)

        root.append(g)

        root.set("width", str(new_width))
        root.set("height", str(new_height))

    # ------------------------------------------------------------
    # OPTIONAL: recolor white
    # ------------------------------------------------------------
    if all_white:

        for elem in root.iter():

            if "fill" in elem.attrib:
                elem.set("fill", "white")

            if "stroke" in elem.attrib:
                elem.set("stroke", "white")

            style = elem.attrib.get("style")

            if style:
                style = re.sub(
                    r"fill\s*:\s*[^;]+",
                    "fill:white",
                    style,
                )

                style = re.sub(
                    r"stroke\s*:\s*[^;]+",
                    "stroke:white",
                    style,
                )

                elem.set("style", style)

    suffix = "_white" if all_white else ""

    new_filename = (
        f"{path.stem}_{new_width}_{new_height}"
        f"{suffix}{path.suffix}"
    )

    new_path = path.with_name(new_filename).resolve()

    tree.write(new_path, encoding="unicode")

    return str(new_path)