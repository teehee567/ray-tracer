#!/bin/bash
set -e

# Check if VULKAN_SDK environment variable is set
if [ -z "$VULKAN_SDK" ]; then
    echo "Error: VULKAN_SDK environment variable is not set. Please set it to the Vulkan SDK installation path."
    exit 1
fi

echo "$VULKAN_SDK"

# Set GLSLC path (note: on macOS, the executable is typically named "glslc" without the .exe extension)
GLSLC_PATH="$VULKAN_SDK/bin/glslc"
OUTPUT_DIR="./src/shaders/out"

mkdir -p "$OUTPUT_DIR"

# Compile the shaders
"$GLSLC_PATH" ./src/shaders/main.comp -o "$OUTPUT_DIR/main.comp.spv"
"$GLSLC_PATH" ./src/shaders/gui.vert -o "$OUTPUT_DIR/gui.vert.spv"
"$GLSLC_PATH" ./src/shaders/gui.frag -o "$OUTPUT_DIR/gui.frag.spv"
"$GLSLC_PATH" ./src/shaders/heatmap.vert -o "$OUTPUT_DIR/heatmap.vert.spv"
"$GLSLC_PATH" ./src/shaders/heatmap.frag -o "$OUTPUT_DIR/heatmap.frag.spv"
"$GLSLC_PATH" ./src/shaders/compositor.vert -o "$OUTPUT_DIR/compositor.vert.spv"
"$GLSLC_PATH" ./src/shaders/compositor.frag -o "$OUTPUT_DIR/compositor.frag.spv"
"$GLSLC_PATH" ./src/shaders/compositor_reduce.comp -o "$OUTPUT_DIR/compositor_reduce.comp.spv"

# Slang path tracer (BIGPLAN Phase 0). SLANGC env var overrides the SDK copy.
# -matrix-layout-column-major is mandatory: glam is column-major and without
# it camera.rotation silently transposes.
SLANGC="${SLANGC:-$VULKAN_SDK/bin/slangc}"
"$SLANGC" ./src/shaders/pt/kernels/mega.slang -target spirv -profile spirv_1_5 -O2 \
    -matrix-layout-column-major -I ./src/shaders/pt/modules \
    -entry main -stage compute -o "$OUTPUT_DIR/pt_mega.spv"
