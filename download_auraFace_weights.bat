@echo off
setlocal

set "MODEL_DIR=%~dp0Models"
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"

set "FAILED=0"
call :download "AuraFace FP32" "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx" "%MODEL_DIR%\glintr100.onnx" || set "FAILED=1"
call :download "YuNet" "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" "%MODEL_DIR%\face_detection_yunet_2023mar.onnx" || set "FAILED=1"

if "%FAILED%"=="1" (
    echo [ERRO] Um ou mais downloads falharam. Nada incompleto ficou em %MODEL_DIR%.
    pause
    endlocal
    exit /b 1
)

echo [OK] Modelos em %MODEL_DIR%
endlocal
exit /b 0

:download
set "LABEL=%~1"
set "URL=%~2"
set "DEST=%~3"
echo ============================================
echo Baixando %LABEL%...
echo ============================================
if exist "%DEST%" del /q "%DEST%"
curl -fL --retry 3 --retry-delay 2 -o "%DEST%" "%URL%"
if errorlevel 1 (
    echo [ERRO] Falha no download de %LABEL%.
    if exist "%DEST%" del /q "%DEST%"
    exit /b 1
)
for %%F in ("%DEST%") do if %%~zF LEQ 0 (
    echo [ERRO] %LABEL% veio vazio.
    del /q "%DEST%"
    exit /b 1
)
echo [OK] %DEST%
exit /b 0
