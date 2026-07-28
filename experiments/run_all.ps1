# Run all experiments sequentially
Write-Host "=== Running All Pipeline Experiments ===" -ForegroundColor Cyan

$venv = ".venv\Scripts\python.exe"
$root = "G:\Projects\SDiffusion\pixel-art-studio"

$experiments = @(
    "01-resolution-pose-fidelity",
    "02-checkpoint-comparison",
    "03-controlnet-sizing",
    "04-pixelate-last-pipeline",
    "05-batch-palette"
)

foreach ($exp in $experiments) {
    Write-Host "`n>>> Running $exp..." -ForegroundColor Yellow
    & "$root\$venv" "$root\experiments\$exp\run.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "!!! $exp failed (exit code $LASTEXITCODE)" -ForegroundColor Red
    } else {
        Write-Host ">>> $exp complete" -ForegroundColor Green
    }
}

Write-Host "`n=== All Experiments Complete ===" -ForegroundColor Cyan
