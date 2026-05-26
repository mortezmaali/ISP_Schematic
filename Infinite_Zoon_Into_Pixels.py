# -*- coding: utf-8 -*-
"""
Created on Sat May 16 14:42:24 2026

@author: Morteza
"""

import cv2
import numpy as np
import math

# ================= USER SETTINGS =================
image_path = r"Downloads/Mt.jpg"   # <-- put your image path here
output_video = "infinite_pixel_zoom.mp4"

save_video = True
video_fps = 30

original_hold_sec = 2
zoom_sec = 8
bayer_hold_sec = 3
reconstruct_sec = 5
final_hold_sec = 2

fullscreen = True
window_name = "Infinite Zoom Into Pixels"

# Bigger number = zoom deeper into pixels
max_zoom = 45

# Center of zoom, 0.5 means center of image
zoom_center_x = 0.5
zoom_center_y = 0.5
# ==================================================


def ease_in_out(t):
    return 0.5 - 0.5 * math.cos(math.pi * t)


def draw_text(frame, text, y, scale=1.1, thickness=3):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (w - tw) // 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 25, y - th - 25), (x + tw + 25, y + 25), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def make_zoom_frame(img, zoom_factor):
    h, w = img.shape[:2]

    crop_w = max(2, int(w / zoom_factor))
    crop_h = max(2, int(h / zoom_factor))

    cx = int(w * zoom_center_x)
    cy = int(h * zoom_center_y)

    x1 = np.clip(cx - crop_w // 2, 0, w - crop_w)
    y1 = np.clip(cy - crop_h // 2, 0, h - crop_h)

    crop = img[y1:y1 + crop_h, x1:x1 + crop_w]

    # Nearest neighbor makes pixels visible
    zoomed = cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)
    return zoomed


def make_bayer_visual(img, zoom_factor):
    h, w = img.shape[:2]

    zoomed = make_zoom_frame(img, zoom_factor)

    # Downsample strongly so the Bayer pattern is visible
    small_w = 120
    small_h = max(2, int(small_w * h / w))
    small = cv2.resize(zoomed, (small_w, small_h), interpolation=cv2.INTER_AREA)

    b, g, r = cv2.split(small)

    bayer_color = np.zeros_like(small)

    # RGGB Bayer pattern
    # Row even, Col even: R
    # Row even, Col odd : G
    # Row odd,  Col even: G
    # Row odd,  Col odd : B
    bayer_color[0::2, 0::2, 2] = r[0::2, 0::2]
    bayer_color[0::2, 1::2, 1] = g[0::2, 1::2]
    bayer_color[1::2, 0::2, 1] = g[1::2, 0::2]
    bayer_color[1::2, 1::2, 0] = b[1::2, 1::2]

    bayer_big = cv2.resize(bayer_color, (w, h), interpolation=cv2.INTER_NEAREST)
    return bayer_big


def make_reconstructed_frame(img, zoom_factor, alpha):
    zoomed = make_zoom_frame(img, zoom_factor)
    bayer = make_bayer_visual(img, zoom_factor)

    # Blend Bayer view back into reconstructed image
    out = cv2.addWeighted(bayer, 1 - alpha, zoomed, alpha, 0)
    return out


# Load image
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("Could not read image. Check image_path.")

h, w = img.shape[:2]

# Video writer
if save_video:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, video_fps, (w, h))
else:
    out = None

# Window
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

if fullscreen:
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
else:
    cv2.resizeWindow(window_name, w, h)


def show_and_write(frame):
    cv2.imshow(window_name, frame)

    if save_video:
        out.write(frame)

    key = cv2.waitKey(int(1000 / video_fps)) & 0xFF
    return key not in [27, ord("q")]


running = True

# 1. Original image hold
for _ in range(original_hold_sec * video_fps):
    frame = img.copy()
    frame = draw_text(frame, "This is a digital image", int(h * 0.12), scale=max(0.8, w / 1100))
    running = show_and_write(frame)
    if not running:
        break

# 2. Infinite zoom into pixels
if running:
    total = zoom_sec * video_fps
    for i in range(total):
        t = i / max(1, total - 1)
        e = ease_in_out(t)

        zoom_factor = 1 + e * (max_zoom - 1)
        frame = make_zoom_frame(img, zoom_factor)

        if t < 0.35:
            text = "Zooming into the image..."
        elif t < 0.70:
            text = "Now the pixels become visible"
        else:
            text = "A camera only records samples"

        frame = draw_text(frame, text, int(h * 0.12), scale=max(0.8, w / 1150))
        running = show_and_write(frame)
        if not running:
            break

# 3. Bayer sensor view
if running:
    for _ in range(bayer_hold_sec * video_fps):
        frame = make_bayer_visual(img, max_zoom)
        frame = draw_text(frame, "Inside the camera: Bayer color filter array", int(h * 0.12),
                          scale=max(0.7, w / 1250))
        running = show_and_write(frame)
        if not running:
            break

# 4. Reconstruct back
if running:
    total = reconstruct_sec * video_fps
    for i in range(total):
        t = i / max(1, total - 1)
        e = ease_in_out(t)

        frame = make_reconstructed_frame(img, max_zoom, e)

        if t < 0.5:
            text = "Demosaicing reconstructs the full-color image"
        else:
            text = "From sensor samples back to a photograph"

        frame = draw_text(frame, text, int(h * 0.12), scale=max(0.7, w / 1250))
        running = show_and_write(frame)
        if not running:
            break

# 5. Final image hold
if running:
    for _ in range(final_hold_sec * video_fps):
        frame = img.copy()
        frame = draw_text(frame, "Digital images are built from tiny color samples", int(h * 0.12),
                          scale=max(0.7, w / 1300))
        running = show_and_write(frame)
        if not running:
            break

if save_video:
    out.release()

cv2.destroyAllWindows()

if save_video:
    print(f"Video saved as: {output_video}")