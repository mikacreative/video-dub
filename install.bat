@echo off
REM video-dub 一键安装脚本
REM 用途：首次使用前安装依赖（核心 + ASR + 翻译 + GUI）
REM 双击或在 cmd 里运行：install.bat

setlocal

echo ========================================
echo   video-dub install
echo ========================================
echo.

cd /d "%~dp0"

REM 检查 uv 是否在 PATH
where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] uv 未安装。请先安装 uv：
    echo   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo   或参考 https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)

echo [1/2] 创建虚拟环境...
uv venv --python 3.12

echo.
echo [2/2] 安装依赖（核心 + ASR + 翻译 + GUI）...
echo        首次安装需要下载 torch (~800MB)，请耐心等待
echo.
uv sync --extra runtime --extra gui

echo.
echo ========================================
echo   安装完成
echo ========================================
echo.
echo 下一步：
echo   - 双击 video-dub.bat 启动 GUI
echo   - 或命令行跑: video-dub.cmd --help
echo.
pause