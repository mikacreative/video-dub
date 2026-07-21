@echo off
REM video-dub 一键安装脚本
REM 用途：首次使用前安装依赖（核心 + ASR + 翻译 + GUI）
REM 双击或在 cmd 里运行：install.bat

setlocal
cd /d "%~dp0"
chcp 65001 >nul

powershell -NoProfile -ExecutionPolicy ByPass -File "%~dp0install.ps1"
if errorlevel 1 (
    echo.
    echo 安装失败，请查看上方错误信息。
    pause
    exit /b 1
)

pause
