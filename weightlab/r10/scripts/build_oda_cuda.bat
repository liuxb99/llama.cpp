@echo off
rem R10 L1 — ODA CUDA build (MSVC host via vcvars64 + Ninja + CUDA 13.3).
rem CUDA needs an MSVC host; R9's CUDA tree used VS 18 2026 generator — this one
rem uses Ninja under vcvars64 per orchestrator instruction. build identity = git sha + flags.
setlocal
rem Sanitize env inherited from git-bash: MSYS2 INCLUDE/LIB pollute MSVC
rem (ucrt64 winnt.h -> C1189 "No supported target architecture"), and bare
rem `git`/`cmake` must resolve for the build-identity sha and configure.
set INCLUDE=
set LIB=
set CPATH=
set PATH=C:\Program Files\Git\cmd;C:\Program Files\CMake\bin;C:\Windows\system32;C:\Windows
set REPO=D:\AI-llama-cpp\llama-wl-r10-driver
set BUILD=%REPO%\build-r10-cuda
set RAW=D:\AI-llama-cpp\r10-evidence-raw\l1
set VCVARS="C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call %VCVARS% || exit /b 1
rem Force MSVC: inherited CC/CXX env vars (git-bash) point at ucrt64 gcc, which CMake
rem would pick over cl.exe. Explicit -D wins over env; nvcc host compiler = cl.
set CC=cl
set CXX=cl
for /f %%i in ('git -C "%REPO%" rev-parse HEAD') do set COMMIT=%%i
if not exist "%RAW%" mkdir "%RAW%"
echo == R10 L1 CUDA configure ==
echo commit=%COMMIT%
echo compiler=cl.exe (VS 18 Community) + nvcc CUDA 13.3, arch sm_89
cmake -S "%REPO%" -B "%BUILD%" -G Ninja -DCMAKE_MAKE_PROGRAM=C:/msys64/ucrt64/bin/ninja.exe -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_OPENSSL=OFF -DLLAMA_ALL_WARNINGS=ON -DLLAMA_BUILD_APP=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DWL_DRIVER_GIT_SHA=%COMMIT% > "%RAW%\oda_cuda_configure.log" 2>&1
if errorlevel 1 (echo CONFIGURE_FAIL & type "%RAW%\oda_cuda_configure.log" & exit /b 1)
echo == build ==
"C:\msys64\ucrt64\bin\ninja.exe" -C "%BUILD%" > "%RAW%\oda_cuda_build.log" 2>&1
if errorlevel 1 (echo BUILD_FAIL & exit /b 1)
echo BUILD_OK exe=%BUILD%\bin\wl-driver.exe
echo BUILD_ID sha=%COMMIT%
endlocal