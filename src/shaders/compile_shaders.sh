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
# Both megakernels use the analytic fallback without PT_LUTS.
SLANGC="${SLANGC:-$VULKAN_SDK/bin/slangc}"
"$SLANGC" -v
# plain string (word-split on use): shader_reload runs this via `sh`, which
# may be dash — no bash arrays here
SLANG_FLAGS="-target spirv -profile spirv_1_5 -O2 -matrix-layout-column-major -I ./src/shaders/pt/modules -I ./src/shaders/pt/modules/bsdf -entry main -stage compute"
"$SLANGC" ./src/shaders/pt/kernels/mega.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_mega.spv"
"$SLANGC" ./src/shaders/pt/kernels/raygen.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_raygen.spv"
"$SLANGC" ./src/shaders/pt/kernels/intersect.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_intersect.spv"
"$SLANGC" ./src/shaders/pt/kernels/shade.slang $SLANG_FLAGS -DPT_LUTS -DPT_RESTIR -DPT_SSS_WALK -o "$OUTPUT_DIR/pt_shade.spv"
"$SLANGC" ./src/shaders/pt/kernels/shadow.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_shadow.spv"
"$SLANGC" ./src/shaders/pt/kernels/accumulate.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_accumulate.spv"
"$SLANGC" ./src/shaders/pt/kernels/lut_bake.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_lut_bake.spv"
"$SLANGC" ./src/shaders/pt/kernels/restir_di_temporal.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_restir_di_temporal.spv"
"$SLANGC" ./src/shaders/pt/kernels/restir_di_spatial.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_restir_di_spatial.spv"

# ReSTIR GI (Phase 5 / M-H). Temporal/spatial trace nothing; resolve does a
# full OpenPBR eval (-DPT_LUTS) and a visibility ray (HW variant below).
"$SLANGC" ./src/shaders/pt/kernels/restir_gi_temporal.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_restir_gi_temporal.spv"
"$SLANGC" ./src/shaders/pt/kernels/restir_gi_spatial.slang $SLANG_FLAGS -o "$OUTPUT_DIR/pt_restir_gi_spatial.spv"
"$SLANGC" ./src/shaders/pt/kernels/restir_gi_resolve.slang $SLANG_FLAGS -DPT_LUTS -o "$OUTPUT_DIR/pt_restir_gi_resolve.spv"

# Hardware ray-query variants (VK_KHR_ray_query, SPV_KHR_ray_query). Same
# kernels with -DPT_HW_RQ; selected at runtime when the device supports it.
"$SLANGC" ./src/shaders/pt/kernels/mega.slang $SLANG_FLAGS -DPT_HW_RQ -o "$OUTPUT_DIR/pt_mega_hw.spv"
"$SLANGC" ./src/shaders/pt/kernels/intersect.slang $SLANG_FLAGS -DPT_HW_RQ -o "$OUTPUT_DIR/pt_intersect_hw.spv"
"$SLANGC" ./src/shaders/pt/kernels/shadow.slang $SLANG_FLAGS -DPT_HW_RQ -o "$OUTPUT_DIR/pt_shadow_hw.spv"
"$SLANGC" ./src/shaders/pt/kernels/restir_di_temporal.slang $SLANG_FLAGS -DPT_HW_RQ -o "$OUTPUT_DIR/pt_restir_di_temporal_hw.spv"
"$SLANGC" ./src/shaders/pt/kernels/restir_gi_resolve.slang $SLANG_FLAGS -DPT_LUTS -DPT_HW_RQ -o "$OUTPUT_DIR/pt_restir_gi_resolve_hw.spv"
