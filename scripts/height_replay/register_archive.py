"""Register two captures of the same part in command XY using original image features."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from z.stereo import Rectifier


def load_reference(scan):
    meta = json.loads((scan/"scan.json").read_text(encoding="utf-8"))
    index = meta["ref_index"]
    path = scan/f"frame_{index:02}.png"
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError(f"Expected a 16-bit reference PNG: {path}")
    rect = Rectifier(np.asarray(meta["camera_matrix"]), np.asarray(meta["dist_coeffs"]), raw.shape[::-1], meta["model"])
    return np.clip(rect(raw.astype(np.float32)/256), 0, 255).astype(np.uint8), meta


def features(image, box):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        raise ValueError("Feature mask is outside the reference image")
    mask = np.zeros_like(image)
    mask[y0:y1, x0:x1] = 255
    points, descriptor = cv2.SIFT_create(contrastThreshold=.015).detectAndCompute(image, mask)
    if descriptor is None:
        raise ValueError("Feature mask has no matches")
    return np.asarray([point.pt for point in points]), descriptor


def match_features(source, target):
    matcher = cv2.BFMatcher()

    def nearest(first, second):
        return {a.queryIdx: a.trainIdx for a,b in matcher.knnMatch(first, second, k=2)
                if a.distance < .72 * b.distance}

    left = nearest(source[1], target[1])
    right = nearest(target[1], source[1])
    matches = [(a,b) for a,b in left.items() if right.get(b) == a]
    if len(matches) < 20:
        raise ValueError("Too few reciprocal image matches")
    a,b = np.asarray(matches).T
    return source[0][a], target[0][b]


def to_xy(pixels, meta, datum, control_height):
    """Intersect the reference rays with a control plane close to the PCB surface."""
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(meta["camera_matrix"]).T
    normal = np.asarray(datum["normal"])
    world = rays * ((datum["distance"] - control_height) / (rays @ normal))[:, None]
    xy = np.linalg.inv(np.column_stack((meta["V_cam"], [0., 0., 1.])))[:2]
    return world @ xy.T + datum["ref_position"]


def fit_rigid(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    signs = np.diag([1., np.linalg.det(vt.T@u.T)])
    rotation = vt.T @ signs @ u.T
    return rotation, b - a @ rotation.T


def register(source, target, tolerance=.4):
    # Reserve one in every four correspondences across the length of the board for validation.
    order = np.argsort(target[:, 0], kind="stable")
    test = order[::4]
    train = np.setdiff1d(order, test)
    a,b = source[train],target[train]
    random = np.random.default_rng(42)
    best = np.zeros(len(a), dtype=bool)
    for _ in range(512):
        pair = random.choice(len(a), 2, replace=False)
        if np.linalg.norm(a[pair[0]]-a[pair[1]]) < 15:
            continue
        rot, t = fit_rigid(a[pair], b[pair])
        fit = np.linalg.norm(a@rot.T+t-b, axis=1) <= tolerance
        if fit.sum() > best.sum():
            best = fit
    if best.sum() < max(15, .55*len(a)):
        raise ValueError("Image matches do not establish a rigid placement")
    rotation, translation = fit_rigid(a[best], b[best])
    delta = np.linalg.norm(source@rotation.T+translation-target, axis=1)
    if np.median(delta[test]) > tolerance or (delta[test] <= tolerance).mean() < .65:
        raise ValueError("Rigid registration failed on held-out image matches")
    return rotation, translation, delta, test


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("source", "target", "source-datum", "target-datum", "out"):
        p.add_argument("--"+label, type=Path, required=True)
    for label in ("source-box", "target-box"):
        p.add_argument("--"+label, nargs=4, type=int, required=True, metavar=("X0","Y0","X1","Y1"))
    p.add_argument("--control-height", type=float, default=1.6)
    args = p.parse_args(argv)
    source_image, source_meta = load_reference(args.source)
    target_image, target_meta = load_reference(args.target)
    a,b = match_features(features(source_image,args.source_box),features(target_image,args.target_box))
    transform, keep = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=3.)
    if transform is None or keep.sum() < 20:
        raise ValueError("Image matches do not establish a common placement")
    keep = keep.ravel().astype(bool)
    sd,td = (json.loads(path.read_text(encoding="utf-8")) for path in (args.source_datum,args.target_datum))
    axy,bxy = (to_xy(pixels,meta,datum,args.control_height) for pixels,meta,datum in
               ((a[keep],source_meta,sd),(b[keep],target_meta,td)))
    rot,t,delta,test = register(axy,bxy)
    stats=dict(source=str(args.source),target=str(args.target),source_datum=str(args.source_datum),
               target_datum=str(args.target_datum),rotation=rot.tolist(),translation_mm=t.tolist(),
               degrees=float(np.degrees(np.arctan2(rot[1,0],rot[0,0]))),control_height_mm=args.control_height,
               reciprocal_matches=len(a),image_inliers=int(keep.sum()),heldout=len(test),
               heldout_median_mm=float(np.median(delta[test])),heldout_p95_mm=float(np.percentile(delta[test],95)),
               heldout_within_0_4_mm=int((delta[test]<=.4).sum()))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(stats,file,ensure_ascii=False,indent=2)
    print(json.dumps(stats,ensure_ascii=False))


if __name__ == "__main__":
    main()
