@echo off

echo ==========================
echo      YOLO TRAINING
echo ==========================

.venv\Scripts\python.exe yolo_main.py ^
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

echo.
echo Training finished!
pause