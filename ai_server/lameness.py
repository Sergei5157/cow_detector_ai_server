import cv2, numpy as np

def compute_hump_index(kpts_xy, kpts_conf, min_conf=0.35):
    if len(kpts_xy) < 7: return None
    pts = []
    for i in range(7):
        x, y = kpts_xy[i]
        c = kpts_conf[i] if kpts_conf is not None and i < len(kpts_conf) else 1.0
        if x > 0 and y > 0 and c >= min_conf: pts.append((x, y))
    if len(pts) < 4: return None
    x0, y0 = pts[0]
    x1, y1 = pts[-1]
    bl = np.hypot(x1 - x0, y1 - y0)
    if bl < 10: return None
    md = 0.0
    for (x, y) in pts[1:-1]:
        d = abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / bl
        if d > md: md = d
    return md / bl * 100.0

def is_side_view(kpts_xy, bbox):
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 10: return False
    xs = [p[0] for p in kpts_xy if p[0] > 0 and p[1] > 0]
    if len(xs) < 4: return False
    return (max(xs) - min(xs)) > bw * 0.4

from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class LamenessRecord:
    cow_id: int
    cam: str
    first_detected: float
    last_seen: float
    avg_hump: float
    peak_hump: float
    samples: int
    clip_path: str = ""
    crop_path: str = ""
    resolved: bool = False