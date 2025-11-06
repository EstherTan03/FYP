import os

import json, csv
import numpy as np
import matplotlib.pyplot as plt

from trainingUI import myDL


def _list_inference_items(inf_dir: str):
    """Return [(filepath, gt_label_str)] in deterministic order."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    items = []
    if not os.path.isdir(inf_dir):
        return items
    # ground-truth = parent folder name
    for cls in sorted(os.listdir(inf_dir), key=str.lower):
        cdir = os.path.join(inf_dir, cls)
        if not os.path.isdir(cdir):
            continue
        files = [f for f in os.listdir(cdir) if f.lower().endswith(exts)]
        files.sort(key=str.lower)
        for fn in files:
            items.append((os.path.join(cdir, fn), cls))
    return items


def _confusion_matrix(y_true_idx, y_pred_idx, k):
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true_idx, y_pred_idx):
        cm[t, p] += 1
    return cm


def _plot_confmat(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_title("Confusion Matrix")
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    thresh = cm.max() / 2 if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _export_inference_report(training_root: str):
    # infer paths
    inf_dir = os.path.join(training_root, "Inference")
    out_dir = os.path.join(training_root, "test")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "predictions.csv")
    out_json = os.path.join(out_dir, "metrics.json")
    out_cmfig = os.path.join(out_dir, "confusion_matrix.png")

    # ground-truth file list
    items = _list_inference_items(inf_dir)  # [(filepath, gt_label)]
    if not items:
        print(f"[WARN] No images found under: {inf_dir}")
        return

    # predictions from myDL (prefer the variant that returns file order)
    try:
        pred_scores, pred_classes, ordered_files = myDL.inferenceFromFile2(inf_dir)
    except Exception:
        # Fallback: some builds only return (scores, classes)
        pred_scores, pred_classes = myDL.inferenceFromFile(inf_dir)
        ordered_files = [fp for fp, _ in items]  # assume same lexicographic order

    # align GT to returned file order (robust to path style)
    norm = lambda p: os.path.normpath(p)
    file_to_gt = {norm(fp): gt for fp, gt in items}
    y_true, y_pred, rows = [], [], []
    classes_seen = sorted({gt for _, gt in items})
    cls2idx = {c: i for i, c in enumerate(classes_seen)}

    for i, of in enumerate(ordered_files):
        fp_norm = norm(of)
        gt_lbl = file_to_gt.get(fp_norm)
        if gt_lbl is None:
            # try filename-only match as last resort
            b = os.path.basename(fp_norm)
            # find first item with same basename
            for fp2, gt2 in items:
                if os.path.basename(fp2) == b:
                    gt_lbl = gt2
                    break
        if gt_lbl is None:
            # skip if cannot determine GT
            continue

        pred_lbl = str(pred_classes[i])
        conf = float(pred_scores[i]) if i < len(pred_scores) else 0.0

        y_true.append(cls2idx[gt_lbl])
        # ensure predicted label is one of the known classes
        if pred_lbl not in cls2idx:
            classes_seen.append(pred_lbl)
            cls2idx[pred_lbl] = len(cls2idx)
        y_pred.append(cls2idx[pred_lbl])

        rows.append({
            "filename": os.path.basename(fp_norm),
            "filepath": fp_norm,
            "ground_truth": gt_lbl,
            "predicted": pred_lbl,
            "confidence": round(conf, 6),
        })

    if not rows:
        print("[WARN] No rows to export (alignment failed?)")
        return

    # compute metrics
    y_true = np.array(y_true);
    y_pred = np.array(y_pred)
    num_classes = len(classes_seen)
    cm = _confusion_matrix(y_true, y_pred, num_classes)

    overall_acc = float((y_true == y_pred).mean())
    per_class_total = cm.sum(axis=1)
    per_class_hit = np.diag(cm)
    per_class_recall = {
        classes_seen[i]: (float(per_class_hit[i]) / max(1, int(per_class_total[i])))
        for i in range(num_classes)
    }

    # save artifacts
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "filepath", "ground_truth", "predicted", "confidence"])
        w.writeheader();
        w.writerows(rows)

    metrics = {
        "overall_accuracy": overall_acc,
        "per_class_recall": per_class_recall,
        "num_images": len(rows),
        "classes": classes_seen,
        "inference_dir": inf_dir,
        "outputs": {
            "predictions_csv": out_csv,
            "confusion_matrix_png": out_cmfig,
            "metrics_json": out_json
        }
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _plot_confmat(cm, classes_seen, out_cmfig)
    print(f"[REPORT] saved: {out_csv}\n[REPORT] saved: {out_json}\n[REPORT] saved: {out_cmfig}")
