# Build apex90-native.exe on Windows (C++17, stdlib only).
# Prefers MSVC cl.exe (run from a Developer PowerShell / vcvars prompt so
# cl.exe is on PATH); falls back to clang++ or g++ if present.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$cl = Get-Command cl.exe -ErrorAction SilentlyContinue
$clang = Get-Command clang++.exe -ErrorAction SilentlyContinue
$gpp = Get-Command g++.exe -ErrorAction SilentlyContinue

if ($cl) {
    Write-Host "building with MSVC cl.exe"
    & cl.exe /nologo /O2 /std:c++17 /EHsc /W3 /Fe:apex90-native.exe apex90_native.cpp
    if ($LASTEXITCODE -ne 0) { throw "cl.exe failed with exit code $LASTEXITCODE" }
    Remove-Item -ErrorAction SilentlyContinue apex90_native.obj
} elseif ($clang) {
    Write-Host "building with clang++"
    & clang++.exe -O2 -std=c++17 -Wall -Wextra -o apex90-native.exe apex90_native.cpp
    if ($LASTEXITCODE -ne 0) { throw "clang++ failed with exit code $LASTEXITCODE" }
} elseif ($gpp) {
    Write-Host "building with g++"
    & g++.exe -O2 -std=c++17 -Wall -Wextra -o apex90-native.exe apex90_native.cpp
    if ($LASTEXITCODE -ne 0) { throw "g++ failed with exit code $LASTEXITCODE" }
} else {
    throw "No C++ compiler found. Install Visual Studio Build Tools (MSVC) or LLVM clang++, then rerun from a Developer PowerShell."
}

& .\apex90-native.exe selftest
if ($LASTEXITCODE -ne 0) { throw "selftest failed" }
Write-Host "built apex90-native.exe"
