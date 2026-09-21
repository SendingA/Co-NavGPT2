"""Metrics for frozen RGB/native-semantic perception comparisons."""
import numpy as np


def semantic_labels(masks, classes, scores, shape):
    labels = np.zeros(shape, dtype=np.uint8)
    confidence = np.full(shape, -np.inf)
    if masks.shape != (len(classes), *shape) or len(scores) != len(classes):
        raise ValueError('Prediction masks must match the original image shape and detection count')
    for mask, category, score in zip(masks, classes, scores):
        if not 0 <= category < 7 or not np.isfinite(score):
            raise ValueError('Invalid category or score')
        select = mask & (score > confidence)
        labels[select], confidence[select] = category + 1, score
    return labels


def confusion(gt, prediction):
    if gt.shape != prediction.shape:
        raise ValueError('GT/prediction shape mismatch')
    valid = gt != 255
    if np.any(gt[valid] > 6) or np.any(prediction > 7):
        raise ValueError('Unexpected label ID')
    return np.bincount((gt[valid].astype(int)*8 + prediction[valid]).ravel(), minlength=64).reshape(8, 8)


def summarize_confusion(matrix):
    matrix = np.asarray(matrix)
    tp = np.diag(matrix)[1:7].astype(float)
    target = matrix.sum(axis=1)[1:7]
    predicted = matrix.sum(axis=0)[1:7]
    union = target + predicted - tp
    iou = np.divide(tp, union, out=np.full(6, np.nan), where=union > 0)
    return {'miou': float(np.nanmean(iou)) if np.any(union > 0) else None,
            'class_iou': [float(x) if np.isfinite(x) else None for x in iou],
            'class_gt_pixels': target.tolist(), 'class_pred_pixels': predicted.tolist()}


def instance_counts(gt, instances, masks, classes, scores, min_pixels=100):
    """Confidence-ordered, one-to-one, class-aware mask matches at IoU >= .5."""
    valid = gt != 255
    counts = np.zeros((6, 3), dtype=np.int64)  # TP, FP, FN
    for category in range(6):
        targets = []
        for instance in np.unique(instances[gt == category+1]):
            mask = (instances == instance) & (gt == category+1)
            if mask.sum() >= min_pixels:
                targets.append(mask)
        remaining = set(range(len(targets)))
        for p in np.argsort(-np.asarray(scores), kind='stable'):
            if classes[p] != category:
                continue
            mask = masks[p] & valid
            if mask.sum() < min_pixels:
                continue
            candidates = []
            for j in sorted(remaining):
                union = np.count_nonzero(mask | targets[j])
                iou = np.count_nonzero(mask & targets[j]) / union if union else 0
                candidates.append((iou, j))
            if candidates and max(candidates)[0] >= .5:
                remaining.remove(max(candidates)[1])
                counts[category, 0] += 1
            else:
                counts[category, 1] += 1
        counts[category, 2] += len(remaining)
    return counts


def summarize_instances(counts):
    tp, fp, fn = np.asarray(counts).sum(axis=0).astype(int)
    return dict(tp=int(tp), fp=int(fp), fn=int(fn),
                precision=float(tp/(tp+fp)) if tp+fp else 0.,
                recall=float(tp/(tp+fn)) if tp+fn else 0.,
                f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.)
