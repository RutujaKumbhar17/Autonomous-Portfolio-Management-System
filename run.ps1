# Windows helper, same targets as the Makefile:  .\run.ps1 [run|quick|simulate|test|docker|docker-verify]
param([ValidateSet("run", "quick", "simulate", "test", "docker", "docker-verify")][string]$Task = "run")
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $env:PYTHONPATH = Join-Path $PSScriptRoot "src"
    switch ($Task) {
        "run"           { python -m apms run --out out }
        "quick"         { python -m apms run --quick --out out-quick }
        "simulate"      { python -m apms simulate --seed 7 --scenario combined --out out\simulation.json }
        "test"          { python -m pytest }
        "docker"        { docker build -t apms .; if ($LASTEXITCODE -eq 0) { docker run --rm -v "${PWD}\out:/srv/apms/out" apms } }
        "docker-verify" { docker build --target verify -t apms-verify . }
    }
    exit $LASTEXITCODE
} finally { Pop-Location }
