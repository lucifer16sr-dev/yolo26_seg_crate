@echo off
python yolo.py --data data.yaml --model yolo26n.pt --epochs 10 --imgsz 640 --batch 8
