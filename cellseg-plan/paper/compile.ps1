# Recompile the paper.
# Requires TinyTeX (installed at %APPDATA%\TinyTeX) or any LaTeX distribution.
#
# Usage:  pwsh -File compile.ps1
# Output: main.pdf

$ErrorActionPreference = 'Stop'

$candidates = @(
    "$env:APPDATA\TinyTeX\bin\windows",
    "$env:USERPROFILE\TinyTeX\bin\windows",
    "C:\TinyTeX\bin\windows"
)
$bin = $candidates | Where-Object { Test-Path (Join-Path $_ 'pdflatex.exe') } | Select-Object -First 1

if (-not $bin) {
    Write-Error "pdflatex not found. Install TinyTeX: https://yihui.org/tinytex/"
    exit 1
}

$env:PATH = "$bin;$env:PATH"
Set-Location $PSScriptRoot

Write-Host "== pass 1 ==" -ForegroundColor Cyan
& pdflatex -interaction=nonstopmode main.tex | Out-Null

Write-Host "== bibtex ==" -ForegroundColor Cyan
& bibtex main | Out-Null

Write-Host "== pass 2 ==" -ForegroundColor Cyan
& pdflatex -interaction=nonstopmode main.tex | Out-Null

Write-Host "== pass 3 ==" -ForegroundColor Cyan
& pdflatex -interaction=nonstopmode main.tex | Out-Null

# Report unresolved references / citations, which are the only warnings that matter here.
$log = Get-Content main.log -Raw
$bad = @()
if ($log -match 'Citation .* undefined') { $bad += 'undefined citations' }
if ($log -match 'Reference .* undefined') { $bad += 'undefined references' }

if (Test-Path main.pdf) {
    $size = [math]::Round((Get-Item main.pdf).Length / 1KB, 1)
    Write-Host ("PDF written: main.pdf  ({0} KB)" -f $size) -ForegroundColor Green
    if ($bad.Count -gt 0) {
        Write-Host ("WARNING: " + ($bad -join ', ')) -ForegroundColor Yellow
    } else {
        Write-Host "No undefined citations or references." -ForegroundColor Green
    }
} else {
    Write-Error "pdflatex did not produce main.pdf - check main.log"
    exit 1
}
