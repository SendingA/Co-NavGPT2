"""Paired map rendering for frozen-observation semantic ablations.

Class IDs are predicted locally; colors never fall back to camera texture.
Recoloring samples masks at existing cloud points without changing geometry.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CLASSES = ("chair", "bed", "potted plant", "toilet", "tv_screen", "couch", "person")
# Index zero is observed geometry without a known semantic label.
PALETTE = np.array([
    [145, 145, 145], [70, 180, 255], [170, 100, 225], [50, 185, 90],
    [245, 200, 70], [240, 130, 45], [80, 210, 195], [225, 110, 175],
], dtype=np.uint8)


def array_hash(array):
    value = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(value.shape).encode())
    h.update(str(value.dtype).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def detection_labels(detections, shape):
    """Resolve overlapping masks by confidence, with deterministic tie breaks."""
    labels = np.zeros(shape, dtype=np.uint8)
    confidence = np.full(shape, -np.inf, dtype=np.float32)
    if detections.mask is None:
        return labels
    for mask, category, score in zip(
        detections.mask, detections.class_id, detections.confidence
    ):
        category = int(category)
        if not 0 <= category < len(CLASSES) or not np.isfinite(score):
            continue
        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape != tuple(shape):
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        selected = mask.astype(bool) & (score > confidence)
        labels[selected] = category + 1
        confidence[selected] = score
    return labels


def point_labels(points_world, camera_to_world, intrinsics, labels):
    """Label the already-filtered cloud using the same frame's predicted masks."""
    points = np.asarray(points_world, dtype=np.float64)
    result = np.zeros(len(points), dtype=np.uint8)
    if not len(points):
        return result
    inverse = np.linalg.inv(np.asarray(camera_to_world, dtype=np.float64))
    camera = points @ inverse[:3, :3].T + inverse[:3, 3]
    valid = np.all(np.isfinite(camera), axis=1) & (camera[:, 2] > 1e-6)
    indices = np.flatnonzero(valid)
    camera = camera[valid]
    uv = np.column_stack((
        camera[:, 0] / camera[:, 2] * intrinsics.fx + intrinsics.cx,
        camera[:, 1] / camera[:, 2] * intrinsics.fy + intrinsics.cy,
    ))
    h, w = labels.shape
    inside = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    pixels = np.rint(uv[inside]).astype(int)
    result[indices[inside]] = labels[pixels[:, 1], pixels[:, 0]]
    return result


def snapped_palette_map(colors, observed):
    """Remove floating-point byte rounding without adding appearance data."""
    colors = np.asarray(colors, dtype=np.float32)
    distances = np.sum((colors[..., None, :] - PALETTE.astype(float)) ** 2, axis=-1)
    result = PALETTE[np.argmin(distances, axis=-1)].copy()
    result[~np.asarray(observed, dtype=bool)] = 0
    return result


def common_crop(explored, padding=12):
    cells = np.argwhere(np.asarray(explored) > 0)
    if not len(cells):
        return (0, explored.shape[0], 0, explored.shape[1])
    low = np.maximum(0, cells.min(axis=0) - padding)
    high = np.minimum(explored.shape, cells.max(axis=0) + padding + 1)
    return (int(low[0]), int(high[0]), int(low[1]), int(high[1]))


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def render_candidate(base, obstacle, edges, frontiers, agent_cells, headings, candidate, crop, goal, semantic_categories=None):
    """Both conditions receive identical framing, legend, geometry and marks."""
    r0, r1, c0, c1 = crop
    pixels = np.asarray(base).copy()
    contours, _ = cv2.findContours(
        (np.asarray(obstacle) > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(pixels, contours, -1, (230, 230, 230), 1)
    # Supply equal explicit class information in both conditions. Otherwise
    # adding class colors and removing texture would be two simultaneous changes.
    if semantic_categories is not None:
        for color in PALETTE[1:]:
            mask = np.all(semantic_categories == color, axis=-1).astype(np.uint8)
            outlines, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(pixels, outlines, -1, tuple(map(int, color)), 1)
    selected = cv2.dilate((edges == candidate + 1).astype(np.uint8), np.ones((3, 3), np.uint8))
    pixels[selected > 0] = [255, 35, 35]
    cropped = np.flipud(pixels[r0:r1, c0:c1])
    height, width = cropped.shape[:2]
    scale = min(480 / width, 480 / height)
    out_w, out_h = max(1, round(width * scale)), max(1, round(height * scale))
    view = Image.fromarray(cropped).resize((out_w, out_h), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (720, 540), (255, 255, 255))
    ox, oy = (480 - out_w) // 2, 45 + (480 - out_h) // 2
    canvas.paste(view, (ox, oy))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), f"Find {goal} | candidate F{candidate}", fill="black", font=_font(20))

    def position(cell):
        row, col = cell
        return (ox + (col - c0 + 0.5) * scale, oy + (r1 - row - 0.5) * scale)

    for index, cell in enumerate(frontiers):
        x, y = position(cell)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white", outline="black")
        draw.text((x + 6, y - 8), f"F{index}", fill="white", stroke_width=2, stroke_fill="black", font=_font(15))
    robot_groups = {}
    for index, (cell, angle) in enumerate(zip(agent_cells, headings)):
        x, y = position(cell)
        dx, dy = 17 * np.sin(angle), -17 * np.cos(angle)
        draw.line((x, y, x + dx, y + dy), fill="white", width=4)
        robot_groups.setdefault(tuple(cell), []).append(index)
    for cell, indices in robot_groups.items():
        x, y = position(cell)
        label = "/".join(map(str, indices))
        radius = 9 if len(indices) == 1 else 16
        draw.ellipse((x - radius, y - 10, x + radius, y + 10), fill="white", outline="black")
        draw.text((x - radius + 2, y - 8), label, fill="black", font=_font(14))
    draw.text((495, 50), "Class palette", fill="black", font=_font(18))
    for index, name in enumerate(("unknown", *CLASSES)):
        y = 82 + index * 30
        draw.rectangle((495, y, 512, y + 17), fill=tuple(PALETTE[index]))
        draw.text((520, y), name, fill="black", font=_font(15))
    for row, text in enumerate(("Colored outlines: class", "Gray: unlabeled geometry", "White lines: obstacles", "Red: selected frontier", "0 / 1: robot IDs", "Black: unobserved")):
        draw.text((495, 340 + row * 24), text, fill="black", font=_font(13))
    return canvas


def save_review_sheet(images, destination):
    """Human review convenience; original per-candidate files remain available."""
    if not images:
        return
    cols = min(2, len(images))
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (720 * cols, 540 * rows), "white")
    for i, item in enumerate(images):
        sheet.paste(item, ((i % cols) * 720, (i // cols) * 540))
    sheet.save(Path(destination))
