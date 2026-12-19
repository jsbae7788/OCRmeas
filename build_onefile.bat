@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY_EXE=C:\Users\BJS1\AppData\Local\Programs\Python\Python310\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

set "BUNDLE_CUDA=0"
set "NO_PAUSE=0"
for %%A in (%*) do (
    if /I "%%~A"=="--bundle-cuda" set "BUNDLE_CUDA=1"
    if /I "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

echo ============================================================
echo   OCRmeas One-File (.exe) Builder (PyInstaller)
echo ============================================================
echo Python: %PY_EXE%

"%PY_EXE%" -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing PyInstaller...
    "%PY_EXE%" -m pip install pyinstaller
    if errorlevel 1 (
        echo [ERROR] Failed to install PyInstaller.
        if "%NO_PAUSE%"=="0" pause
        exit /b 1
    )
)

set "EXTRA_ARGS="
if "%BUNDLE_CUDA%"=="1" (
    echo [INFO] Including NVIDIA CUDA/cuDNN DLLs inside EXE [large file]...
    set "EXTRA_ARGS=--collect-binaries nvidia.cublas --collect-binaries nvidia.cudnn --collect-binaries nvidia.cuda_nvrtc"
)

echo [1/2] Building dist\OCRmeas.exe ...
"%PY_EXE%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --windowed ^
    --name OCRmeas ^
    --collect-data rapidocr ^
    --collect-submodules rapidocr ^
    --collect-all onnxruntime ^
    --hidden-import pymupdf ^
    --hidden-import cv2 ^
    --hidden-import PIL ^
    --hidden-import shapely ^
    --hidden-import pyclipper ^
    --hidden-import omegaconf ^
    --hidden-import yaml ^
    --hidden-import colorlog ^
    --hidden-import PyQt6.QtPrintSupport ^
    --exclude-module torch ^
    --exclude-module torchvision ^
    --exclude-module torchaudio ^
    --exclude-module PyQt5 ^
    --exclude-module customtkinter ^
    --exclude-module scipy ^
    --exclude-module matplotlib ^
    --exclude-module tkinter ^
    --exclude-module pandas ^
    --exclude-module numba ^
    --exclude-module llvmlite ^
    --exclude-module av ^
    --exclude-module sympy ^
    --exclude-module transformers ^
    --exclude-module openvino ^
    --exclude-module paddle ^
    --exclude-module paddleocr ^
    --exclude-module tensorrt ^
    --exclude-module IPython ^
    --exclude-module jupyter ^
    --exclude-module rapidocr_onnxruntime ^
    %EXTRA_ARGS% ^
    "%~dp0main.py"

if errorlevel 1 (
    echo.
    echo [ERROR] Build failed! Check the messages above.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

echo [2/2] Cleaning temporary build files...
if exist "%~dp0build" rmdir /s /q "%~dp0build"
if exist "%~dp0OCRmeas.spec" del /f /q "%~dp0OCRmeas.spec"

echo.
echo ============================================================
echo   BUILD SUCCEEDED!
echo   Output: %~dp0dist\OCRmeas.exe
echo ============================================================
dir "%~dp0dist\OCRmeas.exe"
if "%NO_PAUSE%"=="0" pause
endlocal
exit /b 0
