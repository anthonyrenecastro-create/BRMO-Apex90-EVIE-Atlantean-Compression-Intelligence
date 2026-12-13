$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
python benchmarks/benchmark.py
