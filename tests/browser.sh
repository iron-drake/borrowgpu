#!/bin/bash
# tests/browser.sh <folder>: answers every *.case file there, as run-node.ts does, but with WebGPU in Chromium.
# Without a GPU, Chromium computes the shaders on the CPU (SwiftShader): right, but slow.
cd "$(dirname "$0")/.." && node build.ts tests/browser-page.ts build/browser-page.js || exit 1
limit=${MEMORY:-1200} # MB. Starts only if 3 GB more than that are free, so that nothing else on the computer suffers.
for _ in $(seq 20); do
  free=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$free" -ge $((limit + 3000)) ] && break
  sleep 3
done
[ "$free" -ge $((limit + 3000)) ] || { echo "not started: only $free MB of memory are free"; exit 1; }
exec docker run --rm --init --oom-score-adj=1000 --memory="${limit}m" --memory-swap="${limit}m" --ipc=host -u "$(id -u):$(id -g)" \
  -e HOME=/tmp -v "$PWD:/app:ro" -v "$1:/cases" -w /app mcr.microsoft.com/playwright:v1.66.1-noble \
  node tests/run-browser.mjs
