@echo off

echo ==========================
echo    YOLO PREDICTION
echo ==========================

.venv\Scripts\python.exe yolo_main.py ^
  --predict-only ^
  --model runs/detect/train/crate_train/weights/best.pt ^
  --predict-source test/images ^
  --imgsz 640 ^
  --conf 0.25 ^
  --project predict ^
  --predict-name crate_test

echo.
echo Prediction finished!
pause