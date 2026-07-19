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
echo [2/4] 安装依赖（核心 + ASR + 翻译 + GUI）...
echo        首次安装需要下载 torch (~2GB)，请耐心等待
echo.
uv sync --extra runtime --extra gui

echo.
echo [3/4] 准备 .env 配置...
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo        已从 .env.example 生成 .env，按需填写 HF_TOKEN 等
) else (
    echo        .env 已存在，跳过
)

echo.
echo [4/4] 检查 ffmpeg...
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo        [警告] ffmpeg 不在 PATH。运行前必须安装：
    echo          https://www.gyan.dev/ffmpeg/builds/ 下载后把 bin 加入系统 PATH
) else (
    echo        ffmpeg 已就绪
)

echo.
echo ========================================
echo   安装完成
echo ========================================
echo.
echo 运行前还需要（见 README）：
echo   - 下载 faster-whisper-large-v3 模型到 models\ (约 2.9GB)
echo   - 启动 ComfyUI (TTS/人声分离) 和 Ollama (翻译)
echo   - 说话人聚类需在 .env 填 HF_TOKEN
echo   启动自检会在每次运行开头检查以上项，缺什么会明确提示。
echo.
echo 下一步：
echo   - 双击 video-dub.bat 启动 GUI
echo   - 或命令行跑: video-dub.cmd --help
echo.
pause