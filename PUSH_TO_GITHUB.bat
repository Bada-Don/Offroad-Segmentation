@echo off
echo ========================================
echo Push OFFSEG to GitHub
echo ========================================
echo.

echo Step 1: Initialize Git repository...
git init
echo.

echo Step 2: Add all files...
git add .
echo.

echo Step 3: Create initial commit...
git commit -m "Initial commit: OFFSEG Offroad Segmentation project"
echo.

echo Step 4: Add remote repository...
echo Please enter your GitHub repository URL:
echo Example: https://github.com/yourusername/Offroad-Segmentation.git
set /p REPO_URL="Repository URL: "
git remote add origin %REPO_URL%
echo.

echo Step 5: Push to GitHub...
git branch -M main
git push -u origin main
echo.

echo ========================================
echo ✓ Push complete!
echo ========================================
pause
