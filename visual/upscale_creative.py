import subprocess
import argparse
import os


# -----------------------------
# Core FFmpeg upscaling helpers
# -----------------------------
import math

def upscale_video(input_path, output_path, width=None, height=None, scale_factor=None):

    # Determine target resolution
    if scale_factor:
        scale_expr = f"scale=iw*{scale_factor}:ih*{scale_factor}:flags=lanczos"
        # We need to know the actual numbers to check macroblocks
        # Use ffprobe to get input size
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height",
             "-of", "csv=p=0", input_path],
            capture_output=True, text=True
        )
        in_w, in_h = map(int, probe.stdout.strip().split(','))
        out_w = int(in_w * scale_factor)
        out_h = int(in_h * scale_factor)

    elif width and height:
        out_w, out_h = width, height
        scale_expr = f"scale={width}:{height}:flags=lanczos"
    else:
        raise ValueError("Provide either scale_factor OR width and height.")

    # Compute macroblocks
    mb_w = math.ceil(out_w / 16)
    mb_h = math.ceil(out_h / 16)
    macroblocks = mb_w * mb_h

    # H.264 Level 5.2 limit
    H264_MB_LIMIT = 139264

    # Decide codec
    if macroblocks > H264_MB_LIMIT:
        codec = "libx265"
        extra_flags = ["-tag:v", "hvc1"]
        print(f"Switching to HEVC: {macroblocks} macroblocks exceeds H.264 limit {H264_MB_LIMIT}")
    else:
        codec = "libx264"
        extra_flags = []
        print(f"Using H.264: {macroblocks} macroblocks within limit {H264_MB_LIMIT}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-vf", scale_expr,
        "-c:v", codec,
        "-preset", "slow",
        "-crf", "14",
        "-pix_fmt", "yuv420p",
        "-an",
        *extra_flags,
        output_path
    ]

    print("Running FFmpeg command:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Upscaled video saved to: {output_path}")


def upscale_image(input_path, output_path, width=None, height=None, scale_factor=None):
    """
    Upscale an image using FFmpeg with Lanczos scaling + optional enhancement.
    """
    if scale_factor:
        scale_expr = (
            f"scale=iw*{scale_factor}:ih*{scale_factor}:flags=lanczos,"
            f"eq=contrast=1.05:gamma=1.03,"
            f"unsharp=5:5:0.5"
        )
    elif width and height:
        scale_expr = (
            f"scale={width}:{height}:flags=lanczos,"
            f"eq=contrast=1.05:gamma=1.03,"
            f"unsharp=5:5:0.5"
        )
    else:
        raise ValueError("Provide either scale_factor OR width and height.")

    cmd = [
        "ffmpeg",
        "-i", input_path,
        "-vf", scale_expr,
        "-y",
        output_path
    ]

    print("Running FFmpeg command:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Upscaled image saved to: {output_path}")


# -----------------------------
# CLI
# -----------------------------
