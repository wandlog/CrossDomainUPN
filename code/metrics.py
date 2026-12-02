"""Class-agnostic metrics and paired image bootstrap."""
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = ("R@900@0.50", "R@100@0.50", "AR@100", "CA-AP50", "CA-AP50:95", "Precision@10")

def precision10(ious, order):
    values = ious[order[:10]].numpy()
    matched = np.zeros(values.shape[1], dtype=bool)
    count = 0
    for row in values:
        eligible = np.where(matched, -1, row)
        if eligible.size and eligible.max() >= 0.5:
            matched[eligible.argmax()] = True
            count += 1
    return count / 10

def score_bootstrap(evaluator, samples, hits, counts, p10):
    n = len(counts)
    scores = np.full((n, 100), -np.inf, dtype=np.float32)
    tp = np.zeros((n, 10, 100), dtype=bool)
    fp = np.zeros_like(tp)
    coco_counts = np.zeros(n, dtype=np.int64)
    for index, row in enumerate(evaluator.evalImgs[:n]):
        if row is None:
            continue
        size = len(row["dtScores"])
        scores[index, :size] = row["dtScores"]
        valid = ~row["dtIgnore"]
        matched = row["dtMatches"] > 0
        tp[index, :, :size] = matched & valid
        fp[index, :, :size] = ~matched & valid
        coco_counts[index] = np.count_nonzero(np.asarray(row["gtIgnore"]) == 0)
    out = np.empty((len(samples), len(METRICS)))
    thresholds = np.linspace(0, 1, 101)
    for iteration, indices in enumerate(samples):
        frequency = np.bincount(indices, minlength=n)
        count = int(frequency @ coco_counts)
        order = np.argsort(-scores[indices].reshape(-1), kind="stable")
        sampled_tp = tp[indices].transpose(1, 0, 2).reshape(10, -1)
        sampled_fp = fp[indices].transpose(1, 0, 2).reshape(10, -1)
        t = np.cumsum(sampled_tp[:, order], axis=1, dtype=np.int32)
        f = np.cumsum(sampled_fp[:, order], axis=1, dtype=np.int32)
        recall = t[:, -1] / count
        precision = np.maximum.accumulate((t / np.maximum(t + f, 1))[:, ::-1], axis=1)[:, ::-1]
        samples_p = [np.r_[p, 0][np.searchsorted(row / count, thresholds)].mean()
                     for row, p in zip(t, precision)]
        out[iteration] = (frequency @ hits / (frequency @ counts),
                          recall[0], recall.mean(), samples_p[0], np.mean(samples_p),
                          frequency @ p10 / len(indices))
    return out

def evaluate(source, by_id, samples, ids, counts):
    gt = COCO()
    gt.dataset = {**source, "info": source.get("info", {}),
                  "categories": [{"id": 1, "name": "object"}],
                  "annotations": [{**ann, "category_id": 1} for ann in source["annotations"]]}
    gt.createIndex()
    detections = [
        {"image_id": iid, "category_id": 1, "bbox": box, "score": score}
        for iid in ids for box, score in zip(by_id[iid]["boxes"], by_id[iid]["scores"])
    ]
    ev = COCOeval(gt, gt.loadRes(detections), "bbox")
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][:, :, 0, 0, -1]
    r = ev.eval["recall"][:, 0, 0, -1]
    hits = np.array([by_id[iid]["raw_hits"] for iid in ids])
    p10 = np.array([by_id[iid]["precision10"] for iid in ids])
    point = np.array([hits.sum()/counts.sum(), r[0], r[r >= 0].mean(),
                      p[0][p[0] >= 0].mean(), p[p >= 0].mean(), p10.mean()])
    boot = score_bootstrap(ev, samples, hits, counts, p10)
    np.testing.assert_allclose(boot[0], point, atol=1e-12, rtol=0)
    return point, boot
