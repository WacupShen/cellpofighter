param([string]$Python='python',[string]$TorchIndex='https://download.pytorch.org/whl/cu128')
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
& $Python -c "import sys; assert sys.version_info >= (3,10), 'Python 3.11 recommended; 3.10+ required'"
if ($LASTEXITCODE) { throw 'Select Python 3.11 with -Python C:\path\python.exe' }
if (!(Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $Python -m venv .venv
    if ($LASTEXITCODE) { throw 'Could not create local virtual environment' }
}
$py=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
if ($LASTEXITCODE) { throw 'pip setup failed' }
& $py -m pip install torch torchvision --index-url $TorchIndex
if ($LASTEXITCODE) { throw 'CUDA PyTorch installation failed. Select a compatible -TorchIndex.' }
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'RF-DETR dependency installation failed; preserve this output for diagnosis' }
& $py -m pip freeze | Out-File -LiteralPath environment_installed.txt -Encoding utf8
& $py -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); assert torch.cuda.is_available(), 'Check NVIDIA driver and CUDA PyTorch build'"
if ($LASTEXITCODE) { throw 'CUDA not available' }
Write-Host 'Setup complete. Use .venv\Scripts\python.exe learning_curve.py doctor'
