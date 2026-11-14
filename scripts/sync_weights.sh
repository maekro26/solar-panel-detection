#!/usr/bin/env bash
# Copy the trained weights the service uses out of the experiment repository (yolo_ir) into ./weights.
#
#   scripts/sync_weights.sh [path-to-yolo_ir] [target-dir]
#
# Weights are never committed and never baked into the images: the backend container mounts this folder at /weights.
set -euo pipefail

src="${1:-../yolo_ir}"
dst="${2:-$(cd "$(dirname "$0")/.." && pwd)/weights}"
names=(yolov8n_ir yolov8n_rgb yolo12n_ir yolo12n_rgb solar_boxes_final)

[ -d "$src/runs" ] || { echo "no runs/ folder in $src" >&2; exit 1; }
mkdir -p "$dst"
missing=0
for name in "${names[@]}"; do
  file="$src/runs/$name/weights/best.pt"
  if [ -f "$file" ]; then
    cp "$file" "$dst/$name.pt"
    echo "copied   $name.pt"
  else
    echo "missing  $file" >&2
    missing=1
  fi
done
exit "$missing"
