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
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build.ps1" %*
exit /b %ERRORLEVEL%
