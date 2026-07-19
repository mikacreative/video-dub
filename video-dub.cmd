@echo off
chcp 65001 >nul
REM video-dub CLI 启动器
REM 命令行跑 pipeline: video-dub.cmd --input video.mp4 --target-lang zh

setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv 不存在。请先双击 install.bat 安装依赖。
    exit /b 1
)

".venv\Scripts\python.exe" -m video_dub.pipeline.run %*
