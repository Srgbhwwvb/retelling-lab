#!/bin/sh
set -eu
mkdir -p .models/nli
base=https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/resolve/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c
weights=model_quantized.onnx
checks=nli.sha256
if [ "${1:-}" = --full ]; then
    weights=model.onnx
    checks=nli_full.sha256
fi
for item in config.json tokenizer.json "onnx/$weights"; do
    file=".models/nli/${item##*/}"
    if [ ! -f "$file" ]; then
        curl --retry 3 --connect-timeout 20 --max-time 700 -fsSL "$base/$item" -o "$file.part"
        mv "$file.part" "$file"
    fi
done
shasum -a 256 -c "$checks"
