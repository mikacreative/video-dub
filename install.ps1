# video-dub 一键安装脚本
# 用途：首次使用前安装依赖（核心 + ASR + 翻译 + GUI）
# 运行：install.bat 会自动调用本脚本

# 强制 UTF-8 输出，避免中文在 GBK 控制台里乱码
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "========================================"
Write-Host "  video-dub install"
Write-Host "========================================"
Write-Host ""

Set-Location -Path $PSScriptRoot

# 1/4 检查 uv 是否在 PATH
Write-Host "[1/4] 检查 uv..."
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Host "      uv 未安装，正在自动安装..."
    Write-Host "      如果安装失败，可手动执行："
    Write-Host "        powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    Write-Host ""
    try {
        & powershell -ExecutionPolicy ByPass -NoProfile -c "irm https://astral.sh/uv/install.ps1 | iex"
        $env:PATH = "$env:LOCALAPPDATA\uv;$env:PATH"
        $uv = Get-Command uv -ErrorAction SilentlyContinue
        if (-not $uv) {
            Write-Error "uv 安装后仍找不到。请关闭本窗口，重新打开 cmd 再运行 install.bat"
            exit 1
        }
        Write-Host "      uv 安装完成"
    } catch {
        Write-Error "uv 自动安装失败：$_"
        Write-Host "        https://docs.astral.sh/uv/getting-started/installation/"
        exit 1
    }
} else {
    Write-Host "      uv 已安装"
}

# 2/4 创建虚拟环境
Write-Host ""
Write-Host "[2/4] 创建虚拟环境..."
if (Test-Path ".venv") {
    Write-Host "      .venv 已存在，跳过创建（如需重装请先删除 .venv）"
} else {
    uv venv --python 3.12
    if ($LASTEXITCODE -ne 0) {
        Write-Error "创建虚拟环境失败"
        exit 1
    }
}

# 3/4 安装依赖（先装核心 + GUI，再单独装 CUDA 版 torch）
Write-Host ""
Write-Host "[3/4] 安装依赖（核心 + GUI）..."
uv sync --extra gui
if ($LASTEXITCODE -ne 0) {
    Write-Error "核心依赖安装失败"
    exit 1
}

Write-Host ""
Write-Host "[3/4] 检查已安装的 PyTorch..."
$torchCheck = uv run python -c "
import sys
try:
    import torch
    has_cuda = torch.cuda.is_available()
    version = torch.__version__
    gpu_count = torch.cuda.device_count()
    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        print(f'OK_CUDA|{version}|{gpu_count}|{gpu_name}')
    else:
        print(f'OK_CPU|{version}')
except ImportError:
    print('NOT_INSTALLED')
except Exception as e:
    print(f'ERROR|{e}')
"

if ($torchCheck -match 'OK_CUDA') {
    $parts = $torchCheck -split '\|'
    $version = $parts[1]
    $gpuCount = $parts[2]
    $gpuName = $parts[3]
    Write-Host "      检测到 CUDA 版 PyTorch $version（$gpuCount 块 GPU：$gpuName）"
    Write-Host "      跳过安装，使用已有的版本"
} elseif ($torchCheck -match 'OK_CPU') {
    $parts = $torchCheck -split '\|'
    $version = $parts[1]
    Write-Host "      检测到 CPU 版 PyTorch $version"
    Write-Host "      安装 CUDA 版以获得更好性能（约 2GB，请耐心等待）..."
    Write-Host "      如果网络较慢，可考虑使用国内镜像加速"
    Write-Host ""
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) {
        Write-Error "PyTorch CUDA 版安装失败，保留 CPU 版..."
    } else {
        Write-Host "      CUDA 版安装成功"
    }
} else {
    Write-Host "      未安装 PyTorch，安装 CUDA 版（约 2GB，请耐心等待）..."
    Write-Host "      如果网络较慢，可考虑使用国内镜像加速"
    Write-Host ""
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) {
        Write-Error "PyTorch CUDA 版安装失败，尝试回退到 CPU 版..."
        uv pip install torch torchaudio
        if ($LASTEXITCODE -ne 0) {
            Write-Error "PyTorch 安装失败"
            exit 1
        }
        Write-Host "      已回退到 CPU 版 PyTorch（ASR 性能会较慢）"
    }
}

Write-Host ""
Write-Host "[3/4] 安装运行时依赖（ASR + 翻译）..."
uv sync --extra runtime
if ($LASTEXITCODE -ne 0) {
    Write-Error "运行时依赖安装失败"
    exit 1
}

# 4/4 准备 .env 配置
Write-Host ""
Write-Host "[4/4] 准备 .env 配置..."
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "      已从 .env.example 生成 .env，按需填写 HF_TOKEN 等"
} else {
    Write-Host "      .env 已存在，跳过"
}

# 检查 ffmpeg
Write-Host ""
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    Write-Host "      [警告] ffmpeg 不在 PATH。运行前必须安装："
    Write-Host "        https://www.gyan.dev/ffmpeg/builds/ 下载后把 bin 加入系统 PATH"
} else {
    Write-Host "      ffmpeg 已就绪"
}

Write-Host ""
Write-Host "========================================"
Write-Host "  安装完成"
Write-Host "========================================"
Write-Host ""
Write-Host "运行前还需要（见 README）："
Write-Host "  - 安装 ffmpeg 并加入系统 PATH"
if (-not (Test-Path "models\faster-whisper-large-v3")) {
    Write-Host "  - 下载 faster-whisper-large-v3 模型到 models\ (约 2.9GB)"
}
Write-Host "  - 启动 ComfyUI (TTS/人声分离) 和 Ollama (翻译)"
Write-Host "  - 说话人聚类需在 .env 填 HF_TOKEN"
Write-Host "  启动自检会在每次运行开头检查以上项，缺什么会明确提示。"
Write-Host ""
Write-Host "下一步："
Write-Host "  - 双击 video-dub.bat 启动 GUI"
Write-Host "  - 或命令行跑: video-dub.cmd --help"
Write-Host ""
