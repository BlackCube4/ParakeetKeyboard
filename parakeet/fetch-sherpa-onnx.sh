#!/usr/bin/env bash
# Fetches the sherpa-onnx Android library used by the Parakeet voice input engine:
# the Kotlin API (classes.jar) and the native libraries for arm64-v8a and armeabi-v7a.
# The build with statically linked onnxruntime is used, so no libonnxruntime.so is added.
set -euo pipefail

VERSION=2.0.3
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

curl -fsSL -o "$WORK/sherpa.aar" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$VERSION/sherpa-onnx-static-link-onnxruntime-$VERSION.aar"
unzip -q "$WORK/sherpa.aar" -d "$WORK/aar"

mkdir -p "$ROOT/voiceinput-shared/libs"
cp "$WORK/aar/classes.jar" "$ROOT/voiceinput-shared/libs/sherpa-onnx-$VERSION.jar"

for abi in arm64-v8a armeabi-v7a; do
  mkdir -p "$ROOT/voiceinput-shared/src/main/jniLibs/$abi"
  cp "$WORK/aar/jni/$abi/libsherpa-onnx-jni.so" "$ROOT/voiceinput-shared/src/main/jniLibs/$abi/"
done

echo "sherpa-onnx $VERSION installed"
