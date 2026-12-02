param([Parameter(Mandatory=$true)][string]$CarpetaAnterior)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path $PSScriptRoot -Parent
$taskDestination = Join-Path $taskRoot 'data\private'
if (-not (Test-Path $CarpetaAnterior -PathType Container)) { throw 'No existe la carpeta del programa anterior.' }
$taskCopied=0
foreach ($taskName in @('registrados','registrados_rgb_demo')) {
    $taskSource=Join-Path $CarpetaAnterior $taskName
    $taskTarget=Join-Path $taskDestination $taskName
    if (Test-Path $taskSource -PathType Container) {
        if ((Test-Path $taskTarget) -and @(Get-ChildItem $taskTarget -Force).Count -gt 0) {
            throw "La carpeta de destino $taskName ya contiene registros. No se sobrescribe."
        }
        New-Item -ItemType Directory -Force $taskTarget | Out-Null
        Get-ChildItem -LiteralPath $taskSource -Force | Copy-Item -Destination $taskTarget -Recurse
        $taskCopied++
        Write-Host "Copiado $taskName. El original permanece en su carpeta."
    }
}
if ($taskCopied -eq 0) { throw 'No se encontraron registrados ni registrados_rgb_demo en la carpeta indicada.' }
Write-Host 'No se mezclaron los CSV antiguos con las nuevas pruebas.'
