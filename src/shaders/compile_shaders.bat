:: Check if VULKAN_SDK environment variable is set
if "%VULKAN_SDK%"=="" (
    echo Error: VULKAN_SDK environment variable is not set. Please set it to the Vulkan SDK installation path.
    pause
    exit /b 1
)
echo %VULKAN_SDK%

:: Set GLSLC path and compile shaders
set GLSLC_PATH=%VULKAN_SDK%\Bin\glslc.exe
set OUTPUT_DIR=.\src\shaders\out

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

"%GLSLC_PATH%" .\src\shaders\main.comp -o "%OUTPUT_DIR%\main.comp.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\gui.vert -o "%OUTPUT_DIR%\gui.vert.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\gui.frag -o "%OUTPUT_DIR%\gui.frag.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\heatmap.vert -o "%OUTPUT_DIR%\heatmap.vert.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\heatmap.frag -o "%OUTPUT_DIR%\heatmap.frag.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\compositor.vert -o "%OUTPUT_DIR%\compositor.vert.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\compositor.frag -o "%OUTPUT_DIR%\compositor.frag.spv" || exit /b 1
"%GLSLC_PATH%" .\src\shaders\compositor_reduce.comp -o "%OUTPUT_DIR%\compositor_reduce.comp.spv" || exit /b 1

:: Slang path tracer (BIGPLAN Phase 0). SLANGC env var overrides the SDK copy.
:: -matrix-layout-column-major is mandatory: glam is column-major and without
:: it camera.rotation silently transposes.
:: Both megakernels use the analytic fallback without PT_LUTS.
if "%SLANGC%"=="" set SLANGC=%VULKAN_SDK%\Bin\slangc.exe
"%SLANGC%" -v
set SLANG_FLAGS=-target spirv -profile spirv_1_5 -O2 -matrix-layout-column-major -I .\src\shaders\pt\modules -I .\src\shaders\pt\modules\bsdf -entry main -stage compute
"%SLANGC%" .\src\shaders\pt\kernels\mega.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_mega.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\raygen.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_raygen.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\intersect.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_intersect.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\shade.slang %SLANG_FLAGS% -DPT_LUTS -DPT_RESTIR -DPT_SSS_WALK -o "%OUTPUT_DIR%\pt_shade.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\shadow.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_shadow.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\accumulate.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_accumulate.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\lut_bake.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_lut_bake.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\restir_di_temporal.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_restir_di_temporal.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\restir_di_spatial.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_restir_di_spatial.spv" || exit /b 1

:: ReSTIR GI (Phase 5 / M-H). Temporal/spatial trace nothing; resolve does a
:: full OpenPBR eval (-DPT_LUTS) and a visibility ray (HW variant below).
"%SLANGC%" .\src\shaders\pt\kernels\restir_gi_temporal.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_restir_gi_temporal.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\restir_gi_spatial.slang %SLANG_FLAGS% -o "%OUTPUT_DIR%\pt_restir_gi_spatial.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\restir_gi_resolve.slang %SLANG_FLAGS% -DPT_LUTS -o "%OUTPUT_DIR%\pt_restir_gi_resolve.spv" || exit /b 1

:: Hardware ray-query variants (VK_KHR_ray_query, SPV_KHR_ray_query). Same
:: kernels with -DPT_HW_RQ; selected at runtime when the device supports it.
"%SLANGC%" .\src\shaders\pt\kernels\mega.slang %SLANG_FLAGS% -DPT_HW_RQ -o "%OUTPUT_DIR%\pt_mega_hw.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\intersect.slang %SLANG_FLAGS% -DPT_HW_RQ -o "%OUTPUT_DIR%\pt_intersect_hw.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\shadow.slang %SLANG_FLAGS% -DPT_HW_RQ -o "%OUTPUT_DIR%\pt_shadow_hw.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\restir_di_temporal.slang %SLANG_FLAGS% -DPT_HW_RQ -o "%OUTPUT_DIR%\pt_restir_di_temporal_hw.spv" || exit /b 1
"%SLANGC%" .\src\shaders\pt\kernels\restir_gi_resolve.slang %SLANG_FLAGS% -DPT_LUTS -DPT_HW_RQ -o "%OUTPUT_DIR%\pt_restir_gi_resolve_hw.spv" || exit /b 1
