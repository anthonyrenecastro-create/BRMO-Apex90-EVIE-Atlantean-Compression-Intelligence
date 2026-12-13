#!/usr/bin/env bash
# Build apex90-native (C++17, stdlib only). CXX env overrides compiler choice.
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-}"
if [ -z "$CXX" ]; then
  if command -v g++ >/dev/null 2>&1; then CXX=g++;
  elif command -v clang++ >/dev/null 2>&1; then CXX=clang++;
  else echo "error: no g++ or clang++ found" >&2; exit 1; fi
fi
echo "building with $CXX"
"$CXX" -O2 -std=c++17 -Wall -Wextra -o apex90-native apex90_native.cpp
./apex90-native selftest
