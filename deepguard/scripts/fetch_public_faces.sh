#!/usr/bin/env bash
# Fetches the small public face image sets bundled as examples in dlib and face_recognition.
set -e
mkdir -p data/raw && cd data/raw
for r in davisking/dlib ageitgey/face_recognition; do
  n=$(basename "$r")
  [ -d "$n" ] || git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$r" "$n"
  (cd "$n" && git sparse-checkout set examples)
done
echo "raw images in data/raw"
