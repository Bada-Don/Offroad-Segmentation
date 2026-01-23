@echo off
echo ========================================
echo  Offroad Segmentation - Inference
echo ========================================
echo.
python run_inference.py --data_path "Offroad_Segmentation_Training_Dataset/Offroad_Segmentation_Training_Dataset/val" --model_path "segmentation_head_best.pth" --output_dir "Results"
echo.
echo ========================================
echo  Complete! Check Results folder.
echo ========================================
pause
