"""NMS over every anchor vs prefiltering with OpenCV's own score rule first."""
import time

import cv2
import numpy as np

rng = np.random.default_rng(0)
N = (80 * 80 + 40 * 40 + 20 * 20) * 3  # anchors of a 640x640 YOLO-style head with 3 anchors per cell
THRESHOLD, IOU = 0.25, 0.45


def make_image():
    xy = rng.uniform(0, 600, size=(N, 2))
    wh = rng.uniform(10, 120, size=(N, 2))
    boxes = np.concatenate([xy, wh], axis=1).astype(np.float32)  # x, y, w, h
    scores = rng.uniform(0, 0.2, size=N)  # background anchors: below the threshold
    objects = rng.choice(N, size=300, replace=False)  # a few hundred anchors sit on real objects
    scores[objects] = rng.uniform(0.1, 1.0, size=300)
    scores = scores.astype(np.float32)
    return boxes, scores


def nms_all(boxes, scores):
    return np.asarray(cv2.dnn.NMSBoxes(boxes, scores, THRESHOLD, IOU), dtype=np.int64).reshape(-1)


def nms_prefiltered(boxes, scores):
    candidates = np.flatnonzero(scores.astype(np.float32) > np.float32(THRESHOLD))  # OpenCV's strict rule
    if not len(candidates):
        return np.empty(0, dtype=np.int64)
    kept = cv2.dnn.NMSBoxes(boxes[candidates], scores[candidates], THRESHOLD, IOU)
    return candidates[np.asarray(kept, dtype=np.int64).reshape(-1)]


images = [make_image() for _ in range(200)]
for fn in (nms_all, nms_prefiltered):
    t = time.perf_counter()
    out = [fn(b, s) for b, s in images]
    print(f"{fn.__name__:16s} {1000 * (time.perf_counter() - t) / len(images):6.2f} ms/image")
same = all(np.array_equal(nms_all(b, s), nms_prefiltered(b, s)) for b, s in images)
kept = np.mean([(s > THRESHOLD).sum() for _, s in images])
print(f"anchors/image={N}, above threshold={kept:.0f}, identical={same}")
