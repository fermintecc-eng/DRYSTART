# Ejecutar en PowerShell. Conserva el resto de .wslconfig y crea respaldo.
$ErrorActionPreference = 'Stop'
$taskBuild = [Environment]::OSVersion.Version.Build
if ($taskBuild -lt 22621) {
    throw 'La red mirrored requiere Windows 11 22H2 o posterior. La demo ROS sin cámara funciona sin este ajuste. Consulta LEEME_PRIMERO.md para el siguiente paso.'
}
$taskConfig = Join-Path $env:USERPROFILE '.wslconfig'
$taskLines = @()
if (Test-Path $taskConfig) {
    Copy-Item $taskConfig ($taskConfig + '.ads-backup-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    $taskLines = @(Get-Content $taskConfig)
}
$taskStart = -1
for ($i=0; $i -lt $taskLines.Count; $i++) {
    if ($taskLines[$i].Trim() -eq '[wsl2]') { $taskStart=$i; break }
}
if ($taskStart -lt 0) {
    $taskLines += @('', '[wsl2]', 'networkingMode=mirrored')
} else {
    $taskEnd = $taskLines.Count
    for ($i=$taskStart+1; $i -lt $taskLines.Count; $i++) {
        if ($taskLines[$i].Trim() -match '^\[') { $taskEnd=$i; break }
    }
    $taskFound=$false
    for ($i=$taskStart+1; $i -lt $taskEnd; $i++) {
        if ($taskLines[$i] -match '^\s*networkingMode\s*=') {
            $taskLines[$i]='networkingMode=mirrored'; $taskFound=$true
        }
    }
    if (-not $taskFound) {
        $taskNew = [System.Collections.Generic.List[string]]::new()
        for ($i=0; $i -lt $taskLines.Count; $i++) {
            $taskNew.Add($taskLines[$i])
            if ($i -eq $taskStart) { $taskNew.Add('networkingMode=mirrored') }
        }
        $taskLines = $taskNew.ToArray()
    }
}
[System.IO.File]::WriteAllLines($taskConfig, [string[]]$taskLines, [System.Text.UTF8Encoding]::new($false))
Write-Host 'Configuración guardada. Si existía, se creó una copia de respaldo.'
Write-Host 'Guarda el trabajo abierto en WSL. Después ejecuta wsl --shutdown y vuelve a abrir Ubuntu.'
Write-Host 'Esto permite que ROS en WSL consulte http://127.0.0.1:8000 del programa en Windows.'
