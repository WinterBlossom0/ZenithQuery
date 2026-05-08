@echo off
REM Set up MSVC toolchain
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

REM Set CUDA paths
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
set "CudaToolkitDir=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;C:\Program Files\CMake\bin;%PATH%"

REM Set CMake args for CUDA build with Ninja
set "CMAKE_ARGS=-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=89"
set "CMAKE_GENERATOR=Ninja"

REM Build and install
pip install llama-cpp-python --no-cache-dir --force-reinstall
