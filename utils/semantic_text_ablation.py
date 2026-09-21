"""Spatial category text for frozen semantic maps; no instance inference."""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from utils.semantic_ablation import CLASSES, PALETTE, _font


def plan_labels(semantic, metadata, min_cells=25):
    """Use only current predicted components; share placement across candidates.

    Components are rendering regions, not object instances. Tiny or crowded
    regions remain visible but receive no text. No label is added to unknowns.
    """
    r0, r1, c0, c1 = metadata['crop']
    scale = min(480 / (c1 - c0), 480 / (r1 - r0))
    width, height = round((c1 - c0) * scale), round((r1 - r0) * scale)
    ox, oy = (480 - width) // 2, 45 + (480 - height) // 2

    def position(cell):
        r, c = cell
        return ox + (c - c0 + .5) * scale, oy + (r1 - r - .5) * scale

    # Reserve all frontier IDs and robot markers/headings for every candidate.
    reserved = []
    for frontier in metadata['frontiers']:
        x, y = position(frontier['cell'])
        reserved.append((x - 10, y - 12, x + 38, y + 14))
    for cell in metadata['agent_cells']:
        x, y = position(cell)
        reserved.append((x - 22, y - 24, x + 22, y + 24))

    def overlaps(a, b):
        return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]

    regions = []
    for category, color in zip(CLASSES, PALETTE[1:]):
        mask = np.all(semantic == color, axis=-1).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            if area < min_cells:
                continue
            component = (components == index).astype(np.uint8)
            distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
            anchor = np.unravel_index(np.argmax(distance), distance.shape)
            regions.append((category, area, anchor))
    regions.sort(key=lambda item: (-item[1], item[0], tuple(item[2])))
    font = _font(13)
    probe = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    labels, skipped = [], []
    for category, area, anchor in regions:
        x, y = position(anchor)
        bounds = probe.textbbox((0, 0), category, font=font, stroke_width=2)
        tw, th = bounds[2] - bounds[0], bounds[3] - bounds[1]
        selected = None
        # Deterministic nearby text, without arrows or new geometric features.
        for dx, dy in [(0, 0), (0, -18), (0, 18), (-24, 0), (24, 0),
                       (-24, -18), (24, -18), (-24, 18), (24, 18)]:
            left, top = round(x + dx - tw / 2), round(y + dy - th / 2)
            box = (left, top, left + tw, top + th)
            if box[0] < ox or box[2] > ox + width or box[1] < oy or box[3] > oy + height:
                continue
            if any(overlaps(box, b) for b in reserved):
                continue
            selected = {'category': category, 'component_cells': area,
                        'anchor_cell': list(map(int, anchor)), 'bbox': list(box),
                        'text_origin': [left - bounds[0], top - bounds[1]]}
            reserved.append((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3))
            break
        if selected:
            labels.append(selected)
        else:
            skipped.append({'category': category, 'component_cells': area,
                            'anchor_cell': list(map(int, anchor)), 'reason': 'no nearby collision-free text box'})
    return {'font_size': 13, 'min_component_cells': min_cells,
            'labels': labels, 'skipped': skipped}


def add_labels(image, plan):
    """Return an edited copy and exact alpha support of added text only."""
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for label in plan['labels']:
        draw.text(tuple(label['text_origin']), label['category'],
                  font=_font(plan['font_size']), fill=(0, 0, 0, 255),
                  stroke_width=2, stroke_fill=(255, 255, 255, 255))
    result = Image.alpha_composite(image.convert('RGBA'), overlay).convert('RGB')
    return result, np.asarray(overlay)[:, :, 3] > 0
