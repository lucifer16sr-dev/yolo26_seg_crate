# 🚀 YOLO Training Pipeline (End-to-End Production Workflow)

This project provides a full YOLO computer vision pipeline including:

- Dataset preparation (YOLO format + augmentation)
- Stratified dataset splitting
- Model training (from scratch or fine-tuning)
- Fast inference with custom OpenCV visualization
- CSV logging + YOLO label export
- Continuous dataset improvement loop (AI-assisted labeling)

---

# 📦 1. Environment Setup

## Create virtual environment
python -m venv .venv

## Activate environment
.venv\Scripts\activate

## Install dependencies
pip install -r requirements.txt


# 📊 2. Dataset Preparation (YOLO Split + Augmentation)

## Run dataset splitter
./split_dataset.bat

## OR run manually
python split_with_agument.py ^
  --input-dir labeled ^
  --output-dir Dataset ^
  --train-ratio 0.8 ^
  --val-ratio 0.1

## Output structure

Dataset/
 ├── train/
 ├── val/
 ├── test/
 └── data.yaml

## What this step does

- Converts raw labeled images into YOLO dataset format
- Applies augmentation:
  - Horizontal flip
  - Vertical flip
- Performs stratified splitting (balanced class distribution)
- Automatically generates data.yaml

## Arguments

--input-dir     : Folder containing images + YOLO .txt labels  
--output-dir    : Output dataset directory  
--train-ratio   : Training split ratio (e.g. 0.8)  
--val-ratio     : Validation split ratio (e.g. 0.1)  
remaining data  : automatically assigned to test  

# 🧠 3. Model Training

## Run training
./train_yolo.bat

## OR manually
python yolo_main.py ^
  --model yolo26s.pt ^
  --data Dataset/data.yaml ^
  --epochs 60 ^
  --imgsz 640 ^
  --batch 8 ^
  --lr0 0.001 ^
  --device 0 ^
  --patience 20 ^
  --cos-lr ^
  --multi-scale ^
  --scale 0.5 ^
  --workers 8 ^
  --project train ^
  --name crate_train

## Model options

Base model:
yolo26s.pt

Fine-tuned model:
runs/detect/train/crate_train/weights/best.pt

## Notes

- data.yaml is auto-generated
- hyperparameters are already optimized
- recommended not to change defaults unless required

# 🔍 4. Model Testing / Inference

## Run prediction
./test_yolo.bat

## OR manually
python yolo_main.py ^
  --predict-only ^
  --model runs/detect/train/crate_train/weights/best.pt ^
  --predict-source Dataset/test/images ^
  --imgsz 640 ^
  --conf 0.25 ^
  --project predict ^
  --predict-name crate_test

## Output structure

predict/
 └── crate_test/
      ├── image1.jpg
      ├── image2.jpg
      └── results.csv

## Output details

Images:
- Bounding boxes drawn using custom OpenCV renderer

CSV file includes:
- image name
- inference time (ms)
- class-wise object counts

## TXT FILE OUTPUT
The text files are saved in the source directory for further manual refinement of the training data. You can use local tools to refine the dataset.

TXT files:
- YOLO format:
  class x_center y_center width height

# ⚡ 5. Continuous Improvement Loop

This system is designed for iterative model improvement.

## Workflow cycle

1. Train initial model  
2. Run inference on new data  
3. Use predictions as pre-labeling  
4. Correct mistakes instead of labeling from scratch  
5. Re-run dataset split  
6. Retrain model  

## Run inference
test_yolo.bat

## Fix predictions manually
Use output labels as starting annotation

## Rebuild dataset
split_dataset.bat

## Retrain model
train_yolo.bat

# 🚀 Key Idea

This pipeline eliminates manual labeling from scratch by:

👉 Using trained model predictions as the base for annotations
👉 Continuously improving dataset quality
👉 Increasing mAP with each iteration as more data is prepared

# 📈 Result

- Faster dataset creation
- Better generalization
- Higher accuracy over time
- Reduced labeling workload