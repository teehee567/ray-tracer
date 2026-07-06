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
if "%SLANGC%"=="" set SLANGC=%VULKAN_SDK%\Bin\slangc.exe
"%SLANGC%" .\src\shaders\pt\kernels\mega.slang -target spirv -profile spirv_1_5 -O2 -matrix-layout-column-major -I .\src\shaders\pt\modules -entry main -stage compute -o "%OUTPUT_DIR%\pt_mega.spv" || exit /b 1
