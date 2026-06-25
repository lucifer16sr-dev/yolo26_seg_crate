import argparse
from pathlib import Path
import time
import csv
import cv2
import numpy as np
import torch
from ultralytics import YOLO


# -----------------------------
# DEVICE RESOLUTION
# -----------------------------
def get_device():
    if torch.cuda.is_available():
        print("⚡ GPU detected. Using CUDA.")
        return 0
    print("🧠 No GPU found. Using CPU.")
    return "cpu"


# -----------------------------
# CUSTOM DRAWING
# -----------------------------
def draw_boxes(img, boxes, names):
    """
    boxes: xyxy format from YOLO
    names: class names dict
    """
    for b in boxes:
        x1, y1, x2, y2 = map(int, b[:4])
        cls = int(b[5])
        conf = b[4]

        color = (0, 255, 0) if cls == 0 else (0, 0, 255)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

        label = f"{names.get(cls, cls)} {conf:.2f}"
        cv2.putText(
            img,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA
        )

    return img

# -----------------------------
# POST PROCESS FOR DUPLICATED BBOX
# -----------------------------

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - inter_area + 1e-9

    return inter_area / union


def center_distance(box1, box2):
    c1x = (box1[0] + box1[2]) / 2
    c1y = (box1[1] + box1[3]) / 2
    c2x = (box2[0] + box2[2]) / 2
    c2y = (box2[1] + box2[3]) / 2

    return ((c1x - c2x) ** 2 + (c1y - c2y) ** 2) ** 0.5


def remove_duplicate_boxes(
    boxes,
    iou_thresh=0.6,
    dist_thresh=0.05,   # normalized-ish relative threshold
):
    """
    Hybrid NMS:
    - IoU + center distance + confidence ranking
    """

    if len(boxes) == 0:
        return boxes

    # sort by confidence descending
    boxes = sorted(boxes, key=lambda x: x[4], reverse=True)

    keep = []

    for box in boxes:
        keep_box = True

        for k in keep:

            # same class only
            if int(box[5]) != int(k[5]):
                continue

            # IoU suppression
            if iou(box, k) > iou_thresh:
                keep_box = False
                break

            # center-distance suppression (extra safety)
            if center_distance(box, k) < dist_thresh:
                keep_box = False
                break

        if keep_box:
            keep.append(box)

    return np.array(keep, dtype=np.float32)

# -----------------------------
# EXPORT TEXT
# -----------------------------

def save_yolo_txt(output_path, boxes, img_shape):
    """
    Save detections in YOLO format (normalized):
    class x_center y_center width height
    """

    h, w = img_shape[:2]

    with open(output_path, "w") as f:
        for b in boxes:
            cls = int(b[5])
            x1, y1, x2, y2 = b[:4]

            # pixel coords → center format
            xc = (x1 + x2) / 2.0
            yc = (y1 + y2) / 2.0
            bw = x2 - x1
            bh = y2 - y1

            # normalize
            xc /= w
            yc /= h
            bw /= w
            bh /= h

            f.write(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

def save_classes_txt(output_dir, names_dict):
    """
    Save class names used by the model into classes.txt
    """

    classes_path = output_dir / "classes.txt"

    # ensure correct order by class index
    with open(classes_path, "w") as f:
        for i in sorted(names_dict.keys()):
            f.write(f"{names_dict[i]}\n")

# -----------------------------
# PREDICT DIR VERSIONING
# -----------------------------
def get_unique_output_dir(base_dir: Path) -> Path:
    """
    If directory exists:
    crate_test -> crate_test_2 -> crate_test_3 ...
    """
    if not base_dir.exists():
        return base_dir

    i = 2
    while True:
        new_dir = Path(f"{base_dir}_{i}")
        if not new_dir.exists():
            return new_dir
        i += 1

# -----------------------------
# PREDICTOR CLASS
# -----------------------------
class Predictor:
    def __init__(self, model_path, device, conf=0.25):
        self.model = YOLO(model_path)
        self.device = device
        self.conf = conf

        # class names fallback
        self.names = self.model.names if hasattr(self.model, "names") else {
            0: "side_crate",
            1: "side_front"
        }

    def infer_image(self, img_path):
        img = cv2.imread(str(img_path))
        if img is None:
            return None, 0, 0, 0.0, None

        start = time.time()

        results = next(self.model.predict(
            source=img,
            conf=self.conf,
            device=self.device,
            iou=0.5,
            stream=True,
            verbose=False,
            augment=False,

        ))

        infer_time = (time.time() - start) * 1000  # ms

        # boxes = results.boxes.data.cpu().numpy() if results.boxes is not None else []
        boxes = results.boxes.data.cpu().numpy() if results.boxes is not None else []

        if len(boxes) > 0:
            boxes = remove_duplicate_boxes(
                        boxes,
                        iou_thresh=0.6,
                        dist_thresh=0.03
                    )

        c0 = 0
        c1 = 0

        for b in boxes:
            cls = int(b[5])
            if cls == 0:
                c0 += 1
            elif cls == 1:
                c1 += 1

        annotated = draw_boxes(img, boxes, self.names)

        return annotated, c0, c1, infer_time, boxes


# -----------------------------
# SOURCE PICKER
# -----------------------------
def pick_source(root: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()

    test_images = root / "test" / "images"
    if test_images.exists() and any(test_images.iterdir()):
        return test_images

    return root / "train" / "images"


# -----------------------------
# TRAINING
# -----------------------------
def run_training(args):
    print("\n🚀 Starting Training...\n")

    device = get_device()

    model = YOLO(args.model)

    results = model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        device=device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        cos_lr=args.cos_lr,
        multi_scale=args.multi_scale,
        workers=args.workers,
        scale=args.scale,
        verbose=True,
    )

    print("\n✅ Training Complete")
    print(f"📁 Run saved at: {results.save_dir}")

    return results

def run_prediction(args):

    print("\n🔍 Running Prediction with Custom Predictor...\n")

    device = get_device()
    predictor = Predictor(args.model, device, conf=args.conf)

    source = pick_source(Path.cwd(), args.predict_source)

    if not source.exists():
        raise FileNotFoundError(f"Prediction source not found: {source}")

    # output_dir = Path(args.project) / args.predict_name
    # output_dir.mkdir(parents=True, exist_ok=True)

    base_dir = Path(args.project) / args.predict_name
    output_dir = get_unique_output_dir(base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_classes_txt(source, predictor.names)

    csv_path = output_dir / "results.csv"

    image_files = list(source.glob("*.*"))
    # latencies = []

    rows = []

    for img_path in image_files:
        annotated, c0, c1, t, boxes = predictor.infer_image(img_path)
        
        if annotated is None:
            continue

        # latencies.append(t)

        # save image
        out_img = output_dir / img_path.name
        cv2.imwrite(str(out_img), annotated)

        # txt_path = output_dir / f"{img_path.stem}.txt"
        txt_path = source / f"{img_path.stem}.txt"
        save_yolo_txt(txt_path, boxes, annotated.shape)

        rows.append([img_path.name, f"{t:.2f}", c0, c1])

        print(f"✔ {img_path.name} | {t:.2f}ms | side={c0} front={c1}")

    # -------------------------
    # P95 LATENCY
    # -------------------------
    # p95 = float(np.percentile(latencies, 95)) if latencies else 0

    # write CSV
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "latency_ms", "side_crate", "front_crate"])
        writer.writerows(rows)

        # # summary row
        # writer.writerow([])
        # writer.writerow(["Latency_P95_ms", p95])

    print("\n✅ Prediction Done")
    print(f"📁 Images and Labels are saved at: {output_dir}")
    print(f"📊 CSV saved at: {csv_path}")
    # print(f"⚡ P95 Latency: {p95:.2f} ms")


# -----------------------------
# MAIN
# -----------------------------
def main():
    parser = argparse.ArgumentParser("YOLO Train + Custom Predictor")

    # core
    parser.add_argument("--model", type=str, default="yolo26s.pt")
    parser.add_argument("--data", type=str, default="data.yaml")

    # train
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--device", type=str, default="0")

    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--multi-scale", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scale", type=float, default=0.5)

    parser.add_argument("--project", type=str, default="runs/train")
    parser.add_argument("--name", type=str, default="exp")

    # predict
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--predict-source", type=str, default=None)
    parser.add_argument("--predict-name", type=str, default="predict")
    parser.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args()

    if args.predict_only:
        run_prediction(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()