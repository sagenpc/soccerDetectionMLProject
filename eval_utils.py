"""Shared evaluation helpers: one AP@50 evaluator used for every model, so all
numbers in the comparison come from the same code."""
import numpy as np


def iou_one_to_many(box, boxes):
    """IoU between one box [x1,y1,x2,y2] and an (N,4) array."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) == 0:
        return np.zeros(0)
    ix1 = np.maximum(box[0], boxes[:, 0]); iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2]); iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def average_precision_50(preds, gts, iou_thr=0.5):
    """AP at IoU 0.5 for ONE class.

    preds: list of (image_id, confidence, [x1,y1,x2,y2])
    gts:   dict image_id -> list of [x1,y1,x2,y2]
    Greedy matching in descending confidence; each ground-truth box can be
    matched once. COCO-style 101-point interpolated AP.
    Returns (ap, n_ground_truth).
    """
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return float("nan"), 0
    if not preds:
        return 0.0, n_gt
    preds = sorted(preds, key=lambda p: -p[1])
    used = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
    tp = np.zeros(len(preds))
    for i, (img, _, box) in enumerate(preds):
        g = gts.get(img, [])
        if len(g) == 0:
            continue
        ious = iou_one_to_many(np.asarray(box, float), g)
        ious[used[img]] = -1.0
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr:
            tp[i] = 1
            used[img][j] = True
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    # COCO 101-point AP: at each recall level r, take the best precision
    # reached at recall >= r (0 if that recall is never reached), then average.
    envelope = np.flip(np.maximum.accumulate(np.flip(precision)))
    levels = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, levels, side="left")
    vals = np.where(idx < len(recall), envelope[np.minimum(idx, len(recall) - 1)], 0.0)
    return float(vals.mean()), n_gt
