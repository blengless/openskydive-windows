param([string]$OutputDir='dist')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if (!(Test-Path '.venv\Scripts\python.exe')) {throw 'Prepare .venv per WINDOWS.md first'}
$modelName='vosk-model-small-cn-0.22'
$modelPath=Join-Path $PSScriptRoot "build\$modelName"
& .venv\Scripts\python.exe winapp\fetch_voice.py
if ($LASTEXITCODE -ne 0) {throw 'Voice model preparation failed'}
& .venv\Scripts\python.exe -m PyInstaller --noconfirm --windowed --onedir --distpath $OutputDir --log-level WARN --name OpenSkydive --specpath build --paths . --icon "$PSScriptRoot\winapp\icon.ico" --add-data "$modelPath;$modelName" --collect-binaries vosk --collect-binaries _sounddevice_data --hidden-import _cffi_backend --add-data "$PSScriptRoot\build\sensevoice;sensevoice" --add-data "$PSScriptRoot\build\silero_vad.onnx;." --collect-binaries sherpa_onnx --hidden-import sherpa_onnx.lib._sherpa_onnx --exclude-module tkinter winapp\main.py
if ($LASTEXITCODE -ne 0) {throw 'Packaging failed'}
Copy-Item -LiteralPath LICENSE -Destination (Join-Path $OutputDir 'OpenSkydive\LICENSE.txt')
if (Test-Path WINDOWS.md) {Copy-Item -LiteralPath WINDOWS.md -Destination (Join-Path $OutputDir 'OpenSkydive\WINDOWS.md')}
