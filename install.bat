@echo off
chcp 65001 >nul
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
where uv >/dev/null 2>nul
if errorlevel 1 (
    echo [1/4] uv 未安装，正在自动安装...
    echo         如果安装失败，可手动执行：
    echo           powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo.
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo [ERROR] uv 自动安装失败。请手动安装后重试。
        echo   https://docs.astral.sh/uv/getting-started/installation/
        pause
        exit /b 1
    )
    REM 把刚安装的 uv 加入当前会话 PATH
    set "PATH=%LOCALAPPDATA%\uv;%PATH%"
    where uv >/dev/null 2>nul
    if errorlevel 1 (
        echo [ERROR] uv 安装后仍找不到。请关闭本窗口，重新打开 cmd 再运行 install.bat。
        pause
        exit /b 1
    )
    echo [1/4] uv 安装完成
) else (
    echo [1/4] uv 已安装
)

echo.
echo [2/4] 创建虚拟环境...
uv venv --python 3.12
if errorlevel 1 (
    echo [ERROR] 创建虚拟环境失败
    pause
    exit /b 1
)

echo.
echo [3/4] 安装依赖（核心 + ASR + 翻译 + GUI）...
echo        首次安装需要下载 torch (~2GB)，请耐心等待
echo.
uv sync --extra runtime --extra gui
if errorlevel 1 (
    echo [ERROR] 依赖安装失败
    pause
    exit /b 1
)

echo.
echo [4/4] 准备 .env 配置...
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo        已从 .env.example 生成 .env，按需填写 HF_TOKEN 等
) else (
    echo        .env 已存在，跳过
)

echo.
echo ========================================
echo   安装完成
echo ========================================
echo.
echo 运行前还需要（见 README）：
echo   - 安装 ffmpeg 并加入系统 PATH
if not exist "models\faster-whisper-large-v3" (
echo   - 下载 faster-whisper-large-v3 模型到 models\ (约 2.9GB)
)
echo   - 启动 ComfyUI (TTS/人声分离) 和 Ollama (翻译)
echo   - 说话人聚类需在 .env 填 HF_TOKEN
echo   启动自检会在每次运行开头检查以上项，缺什么会明确提示。
echo.
echo 下一步：
echo   - 双击 video-dub.bat 启动 GUI
echo   - 或命令行跑: video-dub.cmd --help
echo.
pause
