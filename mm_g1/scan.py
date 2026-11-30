"""Port of lmm-g1-box's web/js/mm/scan.js: the 120-ray range scan of Environment-aware Motion Matching.

120 rays over 360 degrees from the ground-projected root in its heading frame, ray 0 ahead and counter-clockwise. The
distance to the nearest obstacle boundary is clipped to [0.15, 1.5] m and stored as proximity, (1.5 - d) / 1.35, so
free space reads 0 and anything at or inside 0.15 m reads 1. Obstacles are given in world coordinates: a circle is
[cx, cy, r] and an oriented box is [cx, cy, yaw, hx, hy] with hx along its own x axis.

The map server samples the same scan on its map (deploy's live/rangescan.py, the op `rangescan` with SCAN_SPEC)."""
import math

import numpy as np

SCAN_SPEC = {'bins': 120, 'fov_deg': 360.0, 'min_range': 0.15, 'max_range': 1.5, 'value': 'proximity'}
BINS, MIN_RANGE, MAX_RANGE = SCAN_SPEC['bins'], SCAN_SPEC['min_range'], SCAN_SPEC['max_range']
_TH = np.arange(BINS) * 2 * math.pi / BINS
U = np.stack((np.cos(_TH), np.sin(_TH)), -1)  # (bins, 2) ray directions in the heading frame


def proximity_of(d):
    return (MAX_RANGE - np.clip(d, MIN_RANGE, MAX_RANGE)) / (MAX_RANGE - MIN_RANGE)


def distance_of(v):
    return MAX_RANGE - np.asarray(v, float) * (MAX_RANGE - MIN_RANGE)


def range_distances(root_xy, root_yaw, circles=(), boxes=()):
    """(bins,) distance along every ray, clipped to MAX_RANGE only."""
    d = np.full(BINS, MAX_RANGE)
    cs, sn = math.cos(root_yaw), math.sin(root_yaw)
    for c in circles:
        dx, dy, r = c[0] - root_xy[0], c[1] - root_xy[1], c[2]
        cx, cy = dx * cs + dy * sn, -dx * sn + dy * cs
        cc = cx * cx + cy * cy
        if cc <= r * r:
            d[:] = 0
            continue
        b = U[:, 0] * cx + U[:, 1] * cy                # (bins,)
        disc = b * b - (cc - r * r)
        t = b - np.sqrt(np.maximum(disc, 0))
        hit = (disc >= 0) & (t >= 0) & (t < d)
        d[hit] = t[hit]
    for box in boxes:
        dx, dy = box[0] - root_xy[0], box[1] - root_xy[1]
        bx, by = dx * cs + dy * sn, -dx * sn + dy * cs
        yaw = box[2] - root_yaw
        ax, ay = math.cos(yaw), math.sin(yaw)
        px, py = -ay, ax
        hx, hy = max(box[3], 1e-9), max(box[4], 1e-9)
        ou, ov = -(bx * ax + by * ay), -(bx * px + by * py)
        du = U[:, 0] * ax + U[:, 1] * ay               # (bins,)
        dv = U[:, 0] * px + U[:, 1] * py               # (bins,)
        enter = np.full(BINS, -np.inf)
        exit_ = np.full(BINS, np.inf)
        miss = np.zeros(BINS, bool)
        for o, dd, h in ((ou, du, hx), (ov, dv, hy)):
            flat = np.abs(dd) < 1e-12
            miss |= flat & (abs(o) > h)
            safe = np.where(flat, 1.0, dd)
            t1, t2 = (-h - o) / safe, (h - o) / safe
            enter = np.where(flat, enter, np.maximum(enter, np.minimum(t1, t2)))
            exit_ = np.where(flat, exit_, np.minimum(exit_, np.maximum(t1, t2)))
        t = np.maximum(enter, 0)
        hit = ~(miss | (enter > exit_) | (exit_ < 0)) & (t < d)
        d[hit] = t[hit]
    return np.clip(d, 0, MAX_RANGE)


def range_scan(root_xy, root_yaw, circles=(), boxes=()):
    """(bins,) float32 proximity values of the scan a root at root_xy facing root_yaw reads."""
    return proximity_of(range_distances(root_xy, root_yaw, circles, boxes)).astype(np.float32)


def ray_ends(root_xy, root_yaw, values=None):
    """(bins, 2) world endpoints of every ray at its measured (or maximum) distance, for drawing the scan."""
    r = np.full(BINS, MAX_RANGE) if values is None else distance_of(values)
    cs, sn = math.cos(root_yaw), math.sin(root_yaw)
    u = U @ np.array([[cs, sn], [-sn, cs]])            # (bins, 2) world directions
    return np.asarray(root_xy, float)[:2][None] + r[:, None] * u
