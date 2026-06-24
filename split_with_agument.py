import os
import random
import shutil
import argparse
import cv2
from collections import defaultdict, Counter


# -------------------------
# SEED
# -------------------------
def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# -------------------------
# LABEL UTIL
# -------------------------
def get_major_class(label_path):
    counts = Counter()

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 1:
                continue
            cls = int(parts[0])
            counts[cls] += 1

    if not counts:
        return None

    if len(counts) > 1 and counts[0] == counts[1]:
        return random.choice([0, 1])

    return counts.most_common(1)[0][0]


# -------------------------
# LABEL I/O
# -------------------------
def read_labels(label_path):
    boxes = []
    with open(label_path, "r") as f:
        for line in f:
            p = line.strip().split()
            if len(p) != 5:
                continue
            c, x, y, w, h = p
            boxes.append([int(c), float(x), float(y), float(w), float(h)])
    return boxes


def write_labels(label_path, boxes):
    with open(label_path, "w") as f:
        for c, x, y, w, h in boxes:
            f.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


# -------------------------
# AUGMENTATION
# -------------------------
def hflip(img, boxes):
    img = cv2.flip(img, 1)
    new_boxes = [[c, 1 - x, y, w, h] for c, x, y, w, h in boxes]
    return img, new_boxes


def vflip(img, boxes):
    img = cv2.flip(img, 0)
    new_boxes = [[c, x, 1 - y, w, h] for c, x, y, w, h in boxes]
    return img, new_boxes


# -------------------------
# FILE COPY
# -------------------------
def copy_pair(img_path, label_path, img_dst, label_dst):
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(label_dst, exist_ok=True)

    shutil.copy2(img_path, img_dst)
    shutil.copy2(label_path, label_dst)


def save_aug(img, boxes, img_path, label_path):
    cv2.imwrite(img_path, img)
    write_labels(label_path, boxes)


# -------------------------
# FIND IMAGE
# -------------------------
def find_image(input_dir, base):
    for ext in [".jpg", ".jpeg", ".png"]:
        p = os.path.join(input_dir, base + ext)
        if os.path.exists(p):
            return p
    return None


# -------------------------
# STRATIFIED SPLIT (FIXED)
# -------------------------
def stratified_split(samples, train_ratio, val_ratio, seed):

    random.seed(seed)

    by_class = defaultdict(list)

    for base, cls in samples:
        by_class[cls].append(base)

    splits = {"train": [], "val": [], "test": []}

    for cls, items in by_class.items():
        random.shuffle(items)

        n = len(items)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])

    return splits


# -------------------------
# MAIN
# -------------------------
def main(input_dir, output_dir, train_ratio, val_ratio, seed=42):

    set_seed(seed)

    images = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    samples = []

    # -------------------------
    # LOAD SAMPLES
    # -------------------------
    for img in images:
        base = os.path.splitext(img)[0]
        label_path = os.path.join(input_dir, base + ".txt")

        if not os.path.exists(label_path):
            continue

        cls = get_major_class(label_path)
        if cls is None:
            continue

        samples.append((base, cls))

    # -------------------------
    # STRATIFIED SPLIT (FIXED)
    # -------------------------
    splits = stratified_split(samples, train_ratio, val_ratio, seed)

    # -------------------------
    # CREATE STRUCTURE
    # -------------------------
    for s in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, s, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, s, "labels"), exist_ok=True)

    # -------------------------
    # PROCESS SPLIT
    # -------------------------
    def process(split_name):
        for base in splits[split_name]:

            img_path = find_image(input_dir, base)
            label_path = os.path.join(input_dir, base + ".txt")

            if img_path is None or not os.path.exists(label_path):
                continue

            img_out = os.path.join(output_dir, split_name, "images")
            lbl_out = os.path.join(output_dir, split_name, "labels")

            # ORIGINAL
            copy_pair(img_path, label_path, img_out, lbl_out)

            # AUGMENT ONLY TRAIN
            if split_name == "train":

                img = cv2.imread(img_path)
                boxes = read_labels(label_path)

                # H-FLIP
                img_h, box_h = hflip(img.copy(), boxes)
                save_aug(
                    img_h,
                    box_h,
                    os.path.join(img_out, base + "_hflip.jpg"),
                    os.path.join(lbl_out, base + "_hflip.txt")
                )

                # V-FLIP
                img_v, box_v = vflip(img.copy(), boxes)
                save_aug(
                    img_v,
                    box_v,
                    os.path.join(img_out, base + "_vflip.jpg"),
                    os.path.join(lbl_out, base + "_vflip.txt")
                )

    for s in ["train", "val", "test"]:
        process(s)

    # -------------------------
    # DATA.YAML
    # -------------------------
    yaml_content = f"""train: ../train/images
val: ../val/images
test: ../test/images

names:
  0: crate_side
  1: crate_front
"""

    with open(os.path.join(output_dir, "data.yaml"), "w") as f:
        f.write(yaml_content)

    # -------------------------
    # SUMMARY
    # -------------------------
    print("\n✅ FINAL DATASET READY (FIXED STRATIFIED SPLIT)")
    print("Total:", len(samples) * 3)
    print("Train:", len(splits["train"]) * 3)
    print("Val:", len(splits["val"]) * 3)
    print("Test:", len(splits["test"]) * 3)


# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    main(
        args.input_dir,
        args.output_dir,
        args.train_ratio,
        args.val_ratio,
        args.seed
    )