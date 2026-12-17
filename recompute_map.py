from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent

test_root = PROJECT_ROOT / "final_test_set" / "test"
test_images = test_root / "images"
test_labels = test_root / "labels"

predictions_dir = PROJECT_ROOT / "test_predictions"

with open(PROJECT_ROOT / "thresholds.json") as f:
    thresholds = json.load(f)


def iou(box1, box2):

    def corners(box):
        x, y, w, h = box
        return x-w/2, y-h/2, x+w/2, y+h/2

    x1, y1, x2, y2 = corners(box1)
    a1, b1, a2, b2 = corners(box2)

    intersection = (
        max(0, min(x2, a2) - max(x1, a1))
        * max(0, min(y2, b2) - max(y1, b1))
    )

    area1 = (x2-x1) * (y2-y1)
    area2 = (a2-a1) * (b2-b1)

    return intersection / (area1 + area2 - intersection + 1e-12)

ground_truth = {}

for image in test_images.glob("*.jpg"):
    label = test_labels / (image.stem + ".txt")
    ground_truth[image.name] = []

    for line in label.read_text().splitlines():
        if not line.strip():
            continue

        values = line.split()

        ground_truth[image.name].append({
            "class_id": int(values[0]),
            "bbox": list(map(float, values[1:5]))
        })

print("Images:", len(ground_truth))
print("Objects:", sum(len(v) for v in ground_truth.values()))
print("Negative images:", sum(not v for v in ground_truth.values()))


def evaluate(predictions, threshold):

    assert set(predictions) == set(ground_truth)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    aps = []

    for cls in range(3):

        gt = {
            img: [obj["bbox"] for obj in objects
                  if obj["class_id"] == cls]
            for img, objects in ground_truth.items()
        }

        n_gt = sum(len(boxes) for boxes in gt.values())
        assert n_gt > 0

        detections = []

        for img, objects in predictions.items():
            for obj in objects:
                if obj["class_id"] == cls:
                    detections.append(
                        (obj["confidence"], img, obj["bbox"])
                    )

        detections.sort(key=lambda x: x[0], reverse=True)

        matched = set()
        tp = []
        fp = []
        scores = []

        for score, img, box in detections:

            best_iou = 0
            best_idx = -1

            for idx, true_box in enumerate(gt[img]):
                if (img, idx) in matched:
                    continue

                overlap = iou(box, true_box)

                if overlap > best_iou:
                    best_iou = overlap
                    best_idx = idx

            if best_iou >= 0.5:
                tp.append(1)
                fp.append(0)
                matched.add((img, best_idx))
            else:
                tp.append(0)
                fp.append(1)

            scores.append(score)

        tp = np.array(tp, dtype=int)
        fp = np.array(fp, dtype=int)
        scores = np.array(scores)

        # Precision and Recall at validation threshold
        mask = scores >= threshold

        total_tp += tp[mask].sum()
        total_fp += fp[mask].sum()
        total_fn += n_gt - tp[mask].sum()

        # AP@0.5 using 101-point interpolation
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)

        recall_curve = cum_tp / n_gt
        precision_curve = cum_tp / (cum_tp + cum_fp)

        ap = np.mean([
            np.max(precision_curve[recall_curve >= r])
            if np.any(recall_curve >= r) else 0
            for r in np.linspace(0, 1, 101)
        ])

        aps.append(ap)

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)

    return {
        "Precision": precision,
        "Recall": recall,
        "mAP50": np.mean(aps),
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn
    }

rows = []

for name, threshold in thresholds.items():

    with open(predictions_dir / f"{name}.json") as f:
        predictions = json.load(f)

    metrics = evaluate(predictions, threshold)

    rows.append({
        "Model": name,
        "ImageSize": int(name.split("_")[0][5:]),
        "Seed": int(name.split("seed")[1]),
        "Threshold": threshold,
        **metrics
    })

df = pd.DataFrame(rows)
print(df.round(4).to_string(index=False))
summary = df.groupby("ImageSize")[
    ["Precision", "Recall", "mAP50"]
].agg(["mean", "std"])

print(summary.round(4))