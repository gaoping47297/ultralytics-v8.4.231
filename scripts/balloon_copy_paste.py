# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Copy-Paste balloon instances onto sea-surface frames for far-field balloon detection training.

Loads balloon RGBA cutouts from a VIA-annotated dataset (e.g. the Matterport balloon_dataset) or a
directory of pre-cut RGBA PNGs, composites them into the lower sky band of sea-surface background
frames with distance-aware scale, blur, haze and color matching, and writes a YOLO detection
dataset (train/val split + data.yaml). A fraction of frames is kept as empty-label negatives.

Examples:
    # 1. Extract background frames from SMD onshore videos: ffmpeg -i onshore1.mp4 -vf fps=2 frames/%06d.jpg
    # 2. Get balloon cutouts: https://github.com/matterport/Mask_RCNN/releases/download/v2.1/balloon_dataset.zip
    python scripts/balloon_copy_paste.py --balloons balloon_dataset/train --backgrounds frames --out datasets/balloon_sea
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_range(s):
    """Parse an 'a-b' or 'n' string into an (int, int) range."""
    if "-" in s:
        lo, hi = s.split("-", 1)
        return int(lo), int(hi)
    return int(s), int(s)


def _find(parent, i):
    """Union-find root lookup with path compression."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def load_via_cutouts(json_path):
    """Extract RGBA balloon cutouts from a VIA 1.x/2.x polygon annotation file.

    Balloons are annotated as possibly several overlapping polygon parts (when occluded or
    self-intersecting), so polygons are grouped into connected components by mask overlap and
    merged per component; degenerate components are dropped by cutout_ok() downstream.
    """
    data = json.loads(Path(json_path).read_text())
    items = data.values() if isinstance(data, dict) else data
    base = Path(json_path).parent
    cutouts = []
    for meta in items:
        img = cv2.imread(str(base / meta.get("filename", "")))
        if img is None:
            continue
        h, w = img.shape[:2]
        regions = meta.get("regions", {})
        polys = []
        for region in regions.values() if isinstance(regions, dict) else regions:
            sa = region.get("shape_attributes", {})
            if sa.get("name") != "polygon":
                continue
            mask = np.zeros((h, w), np.uint8)
            pts = np.asarray([sa["all_points_x"], sa["all_points_y"]], dtype=np.int32).T.reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255)
            if mask.any():
                polys.append(mask)
        if not polys:
            continue
        # Group overlapping polygon parts into instances, then merge each group into one cutout.
        n = len(polys)
        parent = list(range(n))

        for a in range(n):
            for b in range(a + 1, n):
                if cv2.bitwise_and(polys[a], polys[b]).any():
                    parent[_find(parent, a)] = _find(parent, b)
        for root_idx in sorted({_find(parent, i) for i in range(n)}):
            members = [p for i, p in enumerate(polys) if _find(parent, i) == root_idx]
            mask = np.zeros((h, w), np.uint8)
            for p in members:
                mask = cv2.bitwise_or(mask, p)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # seal part seams
            # Fill interior holes: self-intersecting polygons fill with even-odd rule and leave gaps.
            seeds = [p for p in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)) if mask[p[0], p[1]] == 0]
            if seeds and mask.any():
                inv = (mask == 0).astype(np.uint8)
                cv2.floodFill(inv, np.zeros((h + 2, w + 2), np.uint8), (seeds[0][1], seeds[0][0]), 0)
                mask[inv == 1] = 255
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8))  # trim background halo
            ys, xs = np.where(mask > 0)
            if len(xs) < 100:  # skip degenerate annotations
                continue
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            cutouts.append(np.dstack([img[y0:y1, x0:x1], mask[y0:y1, x0:x1]]))
    return cutouts


def cutout_ok(cut, min_ext, min_side, max_hole):
    """Filter out fragment cutouts: slivers, half-objects and polygons with holes."""
    a = cut[..., 3] > 0
    h, w = a.shape
    if min(h, w) < min_side:
        return False
    ar = w / h
    if not 0.4 <= ar <= 2.5:
        return False
    if a.sum() / (h * w) < min_ext:
        return False
    ff = np.zeros((h + 2, w + 2), np.uint8)  # hole check via flood fill from the border
    filled = a.astype(np.uint8).copy()
    cv2.floodFill(filled, ff, (0, 0), 1)
    holes = (~a.astype(bool)) & (filled == 0)
    return holes.sum() / a.sum() <= max_hole


def load_cutouts(root, min_ext=0.5, min_side=24, max_hole=0.2):
    """Load balloon cutouts from a VIA-annotated tree, falling back to pre-cut RGBA PNGs.

    Fragment annotations (partial occluded balloons, slivers, holed polygons) are discarded.
    """
    root = Path(root)
    cutouts = []
    for jp in sorted(root.rglob("*.json")):
        try:
            data = json.loads(jp.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        is_via = isinstance(data, dict) and any(isinstance(m, dict) and "regions" in m for m in data.values())
        is_via = is_via or (
            isinstance(data, list) and bool(data) and isinstance(data[0], dict) and "regions" in data[0]
        )
        if is_via:
            cutouts += load_via_cutouts(jp)
    if not cutouts:
        for pp in sorted(root.rglob("*.png")):
            img = cv2.imread(str(pp), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3 and img.shape[2] == 4 and min(img.shape[:2]) >= 16:
                cutouts.append(img)
    n0 = len(cutouts)
    cutouts = [c for c in cutouts if cutout_ok(c, min_ext, min_side, max_hole)]
    print(
        f"Cutouts: kept {len(cutouts)} / {n0} after fragment filtering (extent>={min_ext}, min_side>={min_side}, holes<={max_hole})"
    )
    return cutouts


def estimate_horizon(img):
    """Estimate the horizon row as the strongest bright-to-dark transition in the middle band."""
    h = img.shape[0]
    row = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(axis=1)
    row = np.convolve(row, np.ones(51) / 51, mode="same")
    lo, hi = int(h * 0.25), min(int(h * 0.9), h - 2)
    if hi - lo < 4:
        return int(h * 0.55)
    return lo + int(np.argmax(np.diff(row[lo:hi])))


def iou(a, b):
    """IoU of two normalized xywh center-format boxes."""
    ix = max(0.0, min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2))
    iy = max(0.0, min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def composite_balloon(img, cut, cx, cy, horizon_y, band_px, haze_rgb, rng, args):
    """Composite one RGBA cutout near (cx, cy) with distance-aware scale, blur, haze and color match.

    Returns the YOLO xywh box (normalized), or None if the placement is invalid.
    """
    h_img, w_img = img.shape[:2]
    t = float(np.clip((horizon_y - cy) / max(band_px, 1), 0.0, 1.0))  # 0 = at horizon (far), 1 = band top (near)
    h_t = max(4, round((args.min_frac + (args.max_frac - args.min_frac) * t**1.5) * h_img))
    w_t = max(1, round(cut.shape[1] * h_t / cut.shape[0]))
    if w_t >= w_img or h_t >= horizon_y:
        return None
    x0 = min(max(cx - w_t // 2, 0), w_img - w_t)
    y0 = min(max(cy - h_t // 2, 0), horizon_y - h_t)  # keep fully above the horizon
    rgba = cv2.resize(cut, (w_t, h_t), interpolation=cv2.INTER_AREA if h_t < cut.shape[0] else cv2.INTER_LINEAR)
    bgr = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    k = max(3, int(0.06 * max(w_t, h_t)) | 1)
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)  # feathered edges

    patch = img[max(0, y0 - h_t) : y0 + 2 * h_t, max(0, x0 - w_t) : min(w_img, x0 + 2 * w_t)]  # local background
    if patch.size:
        shift = patch.reshape(-1, 3).mean(0) - bgr.reshape(-1, 3).mean(0)
        bgr += np.clip(shift, -30, 30) * rng.uniform(0.3, 1.0)  # color match to the sea frame
    bgr *= rng.uniform(0.85, 1.15)  # exposure jitter

    prox = 1.0 - t  # 1 at the horizon
    sigma = 1.2 * prox
    if sigma > 0.2:
        bgr = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma)  # distant balloons are softer
    haze_t = args.haze * prox**2
    bgr = np.clip(bgr * (1 - haze_t) + haze_rgb * haze_t, 0, 255)  # atmospheric perspective

    a3 = alpha[..., None]
    roi = img[y0 : y0 + h_t, x0 : x0 + w_t].astype(np.float32)
    noise_scale = max(2.0, float(np.abs(roi - cv2.GaussianBlur(roi, (0, 0), 2)).mean()))
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    bgr = np.clip(bgr + rng_np.normal(0, noise_scale, bgr.shape), 0, 255)  # re-noise to match local grain
    img[y0 : y0 + h_t, x0 : x0 + w_t] = (roi * (1 - a3) + bgr * a3).astype(np.uint8)
    return ((x0 + w_t / 2) / w_img, (y0 + h_t / 2) / h_img, w_t / w_img, h_t / h_img)


def main():
    """Run the Copy-Paste synthesis pipeline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--balloons", required=True, help="VIA-annotated balloon dataset dir or RGBA cutout PNG dir")
    ap.add_argument("--backgrounds", required=True, help="dir of sea-surface background frames")
    ap.add_argument("--out", required=True, help="output dataset dir (train/val split + data.yaml)")
    ap.add_argument("--per-image", type=str, default="1-4", help="balloon count range per image, e.g. '1-4'")
    ap.add_argument("--val-frac", type=float, default=0.15, help="fraction of images for the val split")
    ap.add_argument("--neg-frac", type=float, default=0.1, help="fraction of frames kept balloon-free (negatives)")
    ap.add_argument("--horizon", type=float, default=None, help="horizon as height fraction (0-1); default auto-detect")
    ap.add_argument("--sky-band", type=float, default=0.4, help="paste band = lower fraction of the sky above horizon")
    ap.add_argument("--min-frac", type=float, default=0.012, help="min balloon height as image fraction (at horizon)")
    ap.add_argument("--max-frac", type=float, default=0.05, help="max balloon height as image fraction (band top)")
    ap.add_argument("--haze", type=float, default=0.45, help="max haze blending strength near the horizon")
    ap.add_argument("--max-iou", type=float, default=0.25, help="max allowed IoU between pasted balloons")
    ap.add_argument("--count", type=int, default=None, help="use only the first N background frames")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    args = ap.parse_args()

    cutouts = load_cutouts(args.balloons)
    if not cutouts:
        raise SystemExit(f"No balloon cutouts found in {args.balloons} (need VIA json or RGBA PNGs)")
    bgs = [p for p in sorted(Path(args.backgrounds).rglob("*")) if p.suffix.lower() in IMG_EXTS]
    if not bgs:
        raise SystemExit(f"No background images found in {args.backgrounds}")
    if args.count:
        bgs = bgs[: args.count]

    rng = random.Random(args.seed)
    rng.shuffle(bgs)
    out = Path(args.out)
    for split in ("train", "val"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    lo, hi = parse_range(args.per_image)
    n_neg = round(len(bgs) * args.neg_frac)
    used, total_boxes, skipped = 0, 0, 0
    for i, bg in enumerate(bgs):
        img = cv2.imread(str(bg))
        if img is None:
            skipped += 1
            continue
        h_img, w_img = img.shape[:2]
        horizon = int(args.horizon * h_img) if args.horizon else estimate_horizon(img)
        band_px = horizon - max(0, int(horizon * (1 - args.sky_band)))
        sky_rows = img[max(0, horizon - int(0.03 * h_img)) : max(1, horizon - 2)]
        haze_rgb = sky_rows.reshape(-1, 3).mean(0).astype(np.float32) if sky_rows.size else np.full(3, 210, np.float32)

        k = 0 if i < n_neg else rng.randint(lo, hi)
        boxes = []
        for _ in range(k * 8):
            if len(boxes) >= k:
                break
            cy = rng.randint(max(0, horizon - band_px), max(0, horizon - 4))
            box = composite_balloon(
                img, rng.choice(cutouts), rng.randrange(w_img), cy, horizon, band_px, haze_rgb, rng, args
            )
            if box is not None and all(iou(box, b) < args.max_iou for b in boxes):
                boxes.append(box)

        split = "val" if rng.random() < args.val_frac else "train"
        name = f"{i:05d}_{bg.stem}.jpg"
        cv2.imwrite(str(out / split / "images" / name), img)
        (out / split / "labels" / f"{name}.txt").write_text(
            "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes)
        )
        used += 1
        total_boxes += len(boxes)

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnames:\n  0: balloon\n"
    )
    print(
        f"Wrote {used} images with {total_boxes} balloon boxes to {out} ({n_neg} negative frames, {skipped} unreadable skipped)"
    )


if __name__ == "__main__":
    main()
