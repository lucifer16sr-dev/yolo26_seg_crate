@echo off

echo ==========================
echo    DATASET SPLIT SCRIPT
echo ==========================

python split_with_agument.py ^
  --input-dir labeled ^
  --output-dir Dataset-new ^
  --train-ratio 0.8 ^
  --val-ratio 0.1

echo.
echo ==========================
echo     SPLIT COMPLETED
echo ==========================
pause