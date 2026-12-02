#!/usr/bin/env bash
# Copy the trained weights the service uses out of the experiment repository (yolo_ir) into ./weights.
#
#   scripts/sync_weights.sh [path-to-yolo_ir] [target-dir]
#
# The released DM-PV models in ./weights are committed (listed in .gitignore); other weights are not. None is baked
# into an image: the backend container mounts this folder at /weights.
set -euo pipefail

src="${1:-../yolo_ir}"
dst="${2:-$(cd "$(dirname "$0")/.." && pwd)/weights}"
names=(yolov8n_ir yolov8n_rgb yolo12n_ir yolo12n_rgb yolov8n_mid_1024 yolo12n_mid_1024 solar_boxes_final)

[ -d "$src/runs" ] || { echo "no runs/ folder in $src" >&2; exit 1; }
mkdir -p "$dst"
missing=0
for name in "${names[@]}"; do
  # The paper-recipe run of the same model, where there is one, else the plain run.
  run="${name}_paper"
  [ -f "$src/runs/$run/weights/best.pt" ] || run="$name"
  file="$src/runs/$run/weights/best.pt"
  if [ -f "$file" ]; then
    cp "$file" "$dst/$name.pt"
    echo "copied   $name.pt   (run $run)"
  else
    echo "missing  $file" >&2
    missing=1
  fi
done
exit "$missing"
