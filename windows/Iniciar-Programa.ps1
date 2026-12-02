param([string]$PythonExe = 'python')
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path $PSScriptRoot -Parent
Push-Location $taskRoot
try {
    & $PythonExe -c "import cv2,numpy,flask; print('Dependencias de vision disponibles')"
    if ($LASTEXITCODE -ne 0) { throw 'Usa el mismo Python con el que ejecutas drive_start12.py, mediante -PythonExe.' }
    Write-Host 'Se inicia la copia adaptada. El programa original permanece en legacy/drive_start12.py.'
    Write-Host 'Para conservar tus usuarios, primero usa Importar-Registros.ps1 o copia las carpetas de registro como indica la guia.'
    & $PythonExe drive_start.py
} finally { Pop-Location }
