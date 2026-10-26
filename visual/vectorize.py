import os
import numpy as np
from PIL import Image
from skimage import measure
from matplotlib.path import Path as MPath
from scipy.ndimage import zoom, binary_closing, binary_opening, gaussian_filter1d  # Added gaussian_filter1d
import cairosvg

# ------------------------------------------------------------
# Post-Processing: Chaikin's Corner Cutting
# ------------------------------------------------------------
def _chaikin_smooth(pts, iterations=1):
    if len(pts) < 3 or iterations < 1:
        return pts
    for _ in range(iterations):
        Q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        R = 0.25 * pts[:-1] + 0.75 * pts[1:]
        
        new_pts = np.empty((2 * len(Q) + 1, 2), dtype=pts.dtype)
        new_pts[0:-1:2] = Q
        new_pts[1:-1:2] = R
        
        new_pts[-1] = new_pts[0]  
        pts = new_pts
    return pts

# ------------------------------------------------------------
# Utility: Sample internal color profile safely
# ------------------------------------------------------------
def _sample_color(arr, poly_pts, w, h):
    xs, ys = poly_pts[:, 0], poly_pts[:, 1]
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
# Main Center‑Subject Vectorizer
# ------------------------------------------------------------
def auto_vectorize_high_res_morphological(
    png_path,
    n_colors=24,
    target_size=512,
    alpha_threshold=30,
    viewbox_size=72.0,
    upsample_factor=8,
    brush_denoise_power=5,         
    post_smooth_iterations=2,
    flatten_tolerance_multiplier=2.5,
    edge_smooth_sigma=1.2  
):
    base_path, _ = os.path.splitext(png_path)
    svg_out_path = base_path + ".svg"
    png_out_path = base_path + "_preview.png"

    img = Image.open(png_path).convert("RGBA")
    padding = 2
    padded_img = Image.new("RGBA", (img.width + 2 * padding, img.height + 2 * padding), (0, 0, 0, 0))
    padded_img.paste(img, (padding, padding))

    arr = np.array(padded_img)
    h, w = arr.shape[:2]

    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    opaque_mask = alpha >= alpha_threshold

    base_dim = max(img.width, img.height)
    adaptive_tolerance = 0.12 if base_dim <= 64 else (0.22 if base_dim <= 128 else 0.38)

    flat = Image.fromarray(rgb).quantize(colors=n_colors, method=Image.MEDIANCUT, dither=Image.NONE)
    flat_rgb = np.array(flat.convert("RGB"))

    mx, my = int(w * 0.10), int(h * 0.10)
    sampled_points = [
        flat_rgb[0, 0], flat_rgb[0, w-1], flat_rgb[h-1, 0], flat_rgb[h-1, w-1],
        flat_rgb[my, mx], flat_rgb[my, w-1-mx], flat_rgb[h-1-my, mx], flat_rgb[h-1-my, w-1-mx]
    ]
    bg_colors = set(tuple(c) for c in sampled_points)
    bg_colors.add((255, 255, 255))

    unique_colors = np.unique(flat_rgb[opaque_mask], axis=0)
    colors = [tuple(c) for c in unique_colors]

    sx = viewbox_size / (w * upsample_factor)
    sy = viewbox_size / (h * upsample_factor)

    all_shapes = []

    for color in colors:
        mask = (flat_rgb == np.array(color)).all(axis=-1) & opaque_mask
        if not mask.any():
            continue

        high_res = zoom(mask.astype(bool), order=0, zoom=upsample_factor)

        if brush_denoise_power > 0:
            y, x = np.ogrid[-brush_denoise_power:brush_denoise_power+1, -brush_denoise_power:brush_denoise_power+1]
            struct_elem = x**2 + y**2 <= brush_denoise_power**2
            high_res = binary_closing(high_res, structure=struct_elem)
            high_res = binary_opening(high_res, structure=struct_elem)

        smoothed = high_res.astype(float)
        contours = measure.find_contours(smoothed, 0.5)

        for contour in contours:
            scaled_tolerance = adaptive_tolerance * upsample_factor * flatten_tolerance_multiplier
            simplified = measure.approximate_polygon(contour, tolerance=scaled_tolerance)
            
            pts = np.array([(x, y) for y, x in simplified], dtype=float)
            if len(pts) < 3:
                continue

            xs, ys = pts[:, 0], pts[:, 1]
            area = 0.5 * np.abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
            if area < 4 * (upsample_factor ** 2):
                continue

            if post_smooth_iterations > 0:
                pts = _chaikin_smooth(pts, iterations=post_smooth_iterations)

            pts_scaled = pts.copy()
            pts_scaled[:, 0] *= sx
            pts_scaled[:, 1] *= sy

            pts_orig = pts / upsample_factor
            fill = _sample_color(arr, pts_orig, w, h)

            is_bg = color in bg_colors

            all_shapes.append({
                "area": float(area),
                "points": pts_scaled,
                "color": fill,
                "is_background": is_bg
            })

    if not all_shapes:
        return None, None

    all_shapes.sort(key=lambda s: s["area"], reverse=True)

    foreground_shapes = [s for s in all_shapes if not s["is_background"]]

    if not foreground_shapes:
        return None, None

    # ------------------------------------------------------------
    # NEW POST-PROCESSING STEP: Smooth nodes directly
    # ------------------------------------------------------------
    if edge_smooth_sigma > 0:
        for s in foreground_shapes:
            # Apply a circular Gaussian window filter across the continuous coordinate loops
            s["points"][:-1] = gaussian_filter1d(s["points"][:-1], sigma=edge_smooth_sigma, axis=0, mode="wrap")
            s["points"][-1] = s["points"][0]  # Force the loop to close

    # Global Centering Engine
    all_pts = np.vstack([s["points"] for s in foreground_shapes])
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)
    shape_cx, shape_cy = (min_x + max_x) / 2, (min_y + max_y) / 2
    dx, dy = (viewbox_size / 2) - shape_cx, (viewbox_size / 2) - shape_cy

    for s in foreground_shapes:
        s["points"][:, 0] += dx
        s["points"][:, 1] += dy

    # ------------------------------------------------------------
    # Render Pristine SVG Output
    # ------------------------------------------------------------
    
    # ------------------------------------------------------------
    # Render Pristine SVG Output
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

    for s in foreground_shapes:
        color_hex = "{:02x}{:02x}{:02x}".format(*s["color"])
        pts_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in s["points"])
        svg_lines.append(
            f'  <polygon fill="#{color_hex}" stroke="#{color_hex}" '
            f'stroke-width="{stroke_width}" stroke-linejoin="round" points="{pts_str}" />'
        )

    svg_lines.append("</svg>")

    with open(svg_out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_lines))

    cairosvg.svg2png(url=svg_out_path, write_to=png_out_path)
    return (svg_out_path, png_out_path)
