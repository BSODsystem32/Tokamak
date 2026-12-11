@echo off
setlocal

if defined INCLUDE goto :msvc_ready

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_INSTALL=%%i"
)

if not defined VS_INSTALL (
    echo [Error] MSVC environment is not initialized and Visual Studio C++ tools were not found.
    echo         Run this script from an x64 Native Tools Command Prompt for VS.
    exit /b 1
)

echo [Tokamak] Initializing MSVC x64 build environment...
call "%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 (
    echo [Error] Failed to initialize the MSVC x64 build environment.
    exit /b 1
)

:msvc_ready
if "%ARCH%"=="" set ARCH=-arch=sm_86
set FLAGS=-O3 -allow-unsupported-compiler -Xcompiler "/O2 /W3 /utf-8 /wd4819 /wd4996 /D_CRT_SECURE_NO_WARNINGS" -Xlinker "/STACK:8388608 /DELAYLOAD:nvcuda.dll" -ldelayimp -Iinclude
set STATIC_FLAGS=-O3 -allow-unsupported-compiler -Xcompiler "/O2 /W3 /utf-8 /wd4819 /wd4996 /D_CRT_SECURE_NO_WARNINGS" -Iinclude

if exist src\tkm.rc (
    where rc.exe >nul 2>nul
    if not errorlevel 1 (
        echo [Tokamak] Embedding tkm.ico into Windows resource...
        rc.exe /nologo src\tkm.rc
        if errorlevel 1 (
            echo [Error] Resource compilation failed!
            exit /b 1
        )
        set RES_FILE=src\tkm.res
    ) else (
        echo [Tokamak] rc.exe not found; building without the optional icon resource.
        set RES_FILE=
    )
) else (
    set RES_FILE=
)

echo [Tokamak] 1/4 Building standalone executable tkm.exe...
nvcc %FLAGS% %ARCH% ^
    src\tkm_registry.c ^
    src\tkm_core.c ^
    src\tkm_codegen.c ^
    src\tkm_safetensors.c ^
    src\tkm_gguf.c ^
    src\tkm_gpu.cu ^
    src\main.c ^
    %RES_FILE% ^
    -lnvrtc -lcuda -lcublas ^
    -o tkm.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] tkm.exe build failed!
    exit /b 1
)

echo [Tokamak] 2/4 Building shared library tkm.dll (+ tkm.lib)...
nvcc --shared %FLAGS% -DTKM_BUILD_DLL %ARCH% ^
    src\tkm_registry.c ^
    src\tkm_core.c ^
    src\tkm_codegen.c ^
    src\tkm_safetensors.c ^
    src\tkm_gguf.c ^
    src\tkm_gpu.cu ^
    -lnvrtc -lcuda -lcublas ^
    -o tkm.dll

if %ERRORLEVEL% neq 0 (
    echo [Error] tkm.dll build failed!
    exit /b 1
)

echo [Tokamak] 3/4 Building static library tkm_static.lib...
nvcc --lib %STATIC_FLAGS% %ARCH% ^
    src\tkm_registry.c ^
    src\tkm_core.c ^
    src\tkm_codegen.c ^
    src\tkm_safetensors.c ^
    src\tkm_gguf.c ^
    src\tkm_gpu.cu ^
    -o tkm_static.lib

if %ERRORLEVEL% neq 0 (
    echo [Error] tkm_static.lib build failed!
    exit /b 1
)

echo [Tokamak] 4/4 Building C ABI examples (DLL and static)...
cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\mnist_idx.c tkm.lib ^
    /Fe:mnist_idx.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] mnist_idx.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\cifar10_bin.c tkm.lib ^
    /Fe:cifar10_bin.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] cifar10_bin.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\hf_llm_chat.c src\tkm_tokenizer.c src\tkm_grammar.c tkm.lib ^
    /Fe:hf_llm_chat.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] hf_llm_chat.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\tkm_serve.c src\tkm_tokenizer.c src\tkm_grammar.c src\tkm_image.c src\tkm_audio.c tkm.lib ws2_32.lib ^
    /Fe:tkm_serve.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] tkm_serve.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\hf_vlm_chat.c src\tkm_tokenizer.c src\tkm_grammar.c src\tkm_image.c tkm.lib ^
    /Fe:hf_vlm_chat.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] hf_vlm_chat.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\hf_whisper_asr.c src\tkm_tokenizer.c src\tkm_audio.c tkm.lib ^
    /Fe:hf_whisper_asr.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] hf_whisper_asr.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\tiny_llm_train.c src\tkm_tokenizer.c tkm.lib ^
    /Fe:tiny_llm_train.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] tiny_llm_train.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\qlora_finetune.c src\tkm_tokenizer.c tkm.lib ^
    /Fe:qlora_finetune.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] qlora_finetune.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\align_finetune.c src\tkm_tokenizer.c src\tkm_image.c tkm.lib ^
    /Fe:align_finetune.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] align_finetune.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\tiny_diffusion_train.c src\tkm_image.c tkm.lib ^
    /Fe:tiny_diffusion_train.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] tiny_diffusion_train.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DTKM_USE_DLL /Iinclude ^
    examples\hf_diffusion.c src\tkm_tokenizer.c src\tkm_image.c tkm.lib ^
    /Fe:hf_diffusion.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] hf_diffusion.exe build failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\mnist_idx.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:mnist_idx_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\cifar10_bin.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:cifar10_bin_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static CIFAR-10 C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\hf_llm_chat.c src\tkm_tokenizer.c src\tkm_grammar.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:hf_llm_chat_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static hf_llm_chat C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\tkm_serve.c src\tkm_tokenizer.c src\tkm_grammar.c src\tkm_image.c src\tkm_audio.c tkm_static.lib ^
    ws2_32.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:tkm_serve_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static tkm_serve C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\hf_vlm_chat.c src\tkm_tokenizer.c src\tkm_grammar.c src\tkm_image.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:hf_vlm_chat_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static hf_vlm_chat C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\hf_whisper_asr.c src\tkm_tokenizer.c src\tkm_audio.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:hf_whisper_asr_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static hf_whisper_asr C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\tiny_llm_train.c src\tkm_tokenizer.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:tiny_llm_train_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static tiny_llm_train C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\qlora_finetune.c src\tkm_tokenizer.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:qlora_finetune_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static qlora_finetune C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\align_finetune.c src\tkm_tokenizer.c src\tkm_image.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:align_finetune_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static align_finetune C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\tiny_diffusion_train.c src\tkm_image.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:tiny_diffusion_train_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static tiny_diffusion_train C ABI link check failed!
    exit /b 1
)

cl.exe /nologo /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
    examples\hf_diffusion.c src\tkm_tokenizer.c src\tkm_image.c tkm_static.lib ^
    "%CUDA_PATH%\lib\x64\cudart.lib" ^
    "%CUDA_PATH%\lib\x64\nvrtc.lib" ^
    "%CUDA_PATH%\lib\x64\cuda.lib" ^
    "%CUDA_PATH%\lib\x64\cublas.lib" ^
    "%CUDA_PATH%\lib\x64\cublasLt.lib" ^
    /Fe:hf_diffusion_static.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] Static hf_diffusion C ABI link check failed!
    exit /b 1
)

echo [Tokamak] 5/5 Building decoupled two-tier audit suite tkm_audit.exe...
nvcc %FLAGS% -Itests %ARCH% ^
    src\tkm_tokenizer.c ^
    src\tkm_grammar.c ^
    src\tkm_image.c ^
    src\tkm_audio.c ^
    tests\tkm_cpu_ref.c ^
    tests\tkm_audit_engine.cu ^
    tests\tkm_audit_math.c ^
    tests\tkm_audit_grammar.c ^
    tests\tkm_audit_image.c ^
    tests\tkm_audit_audio.c ^
    tests\audit_main.c ^
    tkm_static.lib ^
    -lnvrtc -lcuda -lcublas -lcublasLt ^
    -o tkm_audit.exe

if %ERRORLEVEL% neq 0 (
    echo [Error] tkm_audit.exe build failed!
    exit /b 1
)

echo.
echo [Success] Built tkm.exe, tkm.dll (+ import library), tkm_static.lib, C ABI examples, and tkm_audit.exe!