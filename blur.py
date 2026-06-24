import os
import cv2
import argparse

# Supported image formats
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def is_image(file_name):
    return os.path.splitext(file_name.lower())[1] in IMG_EXTS

def blur_image(img, ksize=15):
    # Kernel size must be odd
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(img, (ksize, ksize), 0)

def process_images(input_dir, output_dir, ksize):
    os.makedirs(output_dir, exist_ok=True)

    files = os.listdir(input_dir)
    processed = 0

    for f in files:
        input_path = os.path.join(input_dir, f)

        if not os.path.isfile(input_path) or not is_image(f):
            continue

        img = cv2.imread(input_path)
        if img is None:
            print(f"Skipping unreadable file: {f}")
            continue

        blurred = blur_image(img, ksize)

        output_path = os.path.join(output_dir, f)
        cv2.imwrite(output_path, blurred)

        processed += 1
        print(f"Processed: {f}")

    print(f"\nDone. Total images processed: {processed}")

def main():
    parser = argparse.ArgumentParser(description="Batch blur images using OpenCV")

    parser.add_argument("--input", required=True, help="Input folder path")
    parser.add_argument("--output", required=True, help="Output folder path")
    parser.add_argument("--ksize", type=int, default=15, help="Blur kernel size (odd number recommended)")

    args = parser.parse_args()

    process_images(args.input, args.output, args.ksize)

if __name__ == "__main__":
    main()