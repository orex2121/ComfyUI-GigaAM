@echo off
setlocal
chcp 65001 >nul
set "PY=%~dp0..\..\..\python_embeded\python.exe"
if not exist "%PY%" (
    echo Python not found at "%PY%"
    exit /b 1
)
set "LOCK=%TEMP%\gigaam-%RANDOM%-%RANDOM%.txt"
echo Checking ComfyUI PyTorch packages...
"%PY%" -c "from importlib.metadata import version; print(*(p+'=='+version(p) for p in ('torch','torchvision','torchaudio')), sep='\n')" > "%LOCK%"
if errorlevel 1 goto fail
type "%LOCK%"
"%PY%" -c "import torch, torchvision, torchaudio; print('CUDA build:', torch.version.cuda)"
if errorlevel 1 goto fail

echo Installing runtime dependencies with PyTorch versions locked...
"%PY%" -m pip install --constraint "%LOCK%" "hydra-core==1.3.*" "omegaconf==2.3.*" "numpy==2.*" soundfile sentencepiece tqdm audiotsm onnx onnxruntime "pyannote.audio>=4,<5"
if errorlevel 1 goto fail
rem Keep ComfyUI's shared ONNX packages. GigaAM pins older export dependencies.
"%PY%" -c "from gigaam import GigaAMVAD; from gigaam.language import LanguageEmbedding; print('GigaAM v4 API OK')" 2>nul
if errorlevel 1 (
    "%PY%" -m pip install --force-reinstall --no-deps "gigaam @ git+https://github.com/salute-developers/GigaAM.git@e9bbf2e773eedd217c6f0d3b89b9728c41332b7d"
    if errorlevel 1 goto fail
)
echo Verifying imports and PyTorch versions...
"%PY%" -c "import sys, pathlib, importlib.metadata as m; lock=pathlib.Path(sys.argv[1]).read_text().splitlines(); sys.exit('PyTorch versions changed') if any(m.version(p)!=v for p,v in (s.split('==') for s in lock)) else None; import torch, torchvision, torchaudio, gigaam, soundfile, sentencepiece; from pyannote.audio import Pipeline; from audiotsm import wsola; print('OK:',torch.__version__,'CUDA available:',torch.cuda.is_available())" "%LOCK%"
if errorlevel 1 goto fail
del /q "%LOCK%"
echo Installation complete. Restart ComfyUI.
if /i not "%~1"=="--no-pause" pause
exit /b 0

:fail
if exist "%LOCK%" del /q "%LOCK%"
echo Installation or import check failed. See the error above.
if /i not "%~1"=="--no-pause" pause
exit /b 1
