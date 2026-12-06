# Recompile the Chinese version of the paper (main-zh.tex).
#
# The Chinese version needs XeLaTeX + ctex, so it is a separate script from
# compile.ps1 (which uses pdflatex for the English version).
#
# Usage:  pwsh -File compile-zh.ps1
# Output: main-zh.pdf

$ErrorActionPreference = 'Stop'

$candidates = @(
    "$env:APPDATA\TinyTeX\bin\windows",
    "$env:USERPROFILE\TinyTeX\bin\windows",
    "C:\TinyTeX\bin\windows"
)
$bin = $candidates | Where-Object { Test-Path (Join-Path $_ 'xelatex.exe') } | Select-Object -First 1

if (-not $bin) {
    Write-Error "xelatex not found. Install TinyTeX and run: tlmgr install ctex xecjk fandol"
    exit 1
}

$env:PATH = "$bin;$env:PATH"
Set-Location $PSScriptRoot

Write-Host "== xelatex pass 1 ==" -ForegroundColor Cyan
& xelatex -interaction=nonstopmode main-zh.tex | Out-Null

Write-Host "== bibtex ==" -ForegroundColor Cyan
& bibtex main-zh | Out-Null

Write-Host "== xelatex pass 2 ==" -ForegroundColor Cyan
& xelatex -interaction=nonstopmode main-zh.tex | Out-Null

Write-Host "== xelatex pass 3 ==" -ForegroundColor Cyan
& xelatex -interaction=nonstopmode main-zh.tex | Out-Null

$logPath = 'main-zh.log'
if (-not (Test-Path $logPath)) {
    Write-Error "main-zh.log not found - xelatex did not run"
    exit 1
}
$log = Get-Content $logPath -Raw
$bad = @()
if ($log -match 'Citation .* undefined') { $bad += 'undefined citations' }
if ($log -match 'Reference .* undefined') { $bad += 'undefined references' }
if ($log -match 'Missing character') { $bad += 'missing glyphs (check the CJK font)' }

if (Test-Path main-zh.pdf) {
    $size = [math]::Round((Get-Item main-zh.pdf).Length / 1KB, 1)
    Write-Host ("PDF written: main-zh.pdf  ({0} KB)" -f $size) -ForegroundColor Green
    if ($bad.Count -gt 0) {
        Write-Host ("WARNING: " + ($bad -join ', ')) -ForegroundColor Yellow
    } else {
        Write-Host "No undefined citations, references, or missing glyphs." -ForegroundColor Green
    }
} else {
    Write-Error "xelatex did not produce main-zh.pdf - check main-zh.log"
    exit 1
}
