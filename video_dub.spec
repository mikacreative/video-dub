# video-dub.spec — PyInstaller 单文件 GUI 打包（备选方案，未启用）
#
# 当前发布方式：双击 install.bat + video-dub.bat（v0.1）
#   - install.bat: uv sync --extra runtime --extra gui
#   - video-dub.bat: 启动 GUI
#   - video-dub.cmd: 命令行入口
#
# 本 spec 保留是因为 PyInstaller 是常见需求；如果想试：
#   pyinstaller --clean video_dub.spec
# 注意：含 torch + whisperx 后 PyInstaller 经常挂死（已实测），
# 不建议在含这些依赖时打 PyInstaller onefile。

# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

block_cipher = None

# video_dub 包
video_dub_datas = []
video_dub_hidden = collect_submodules("video_dub")

# PySide6 / shiboken6 — PyInstaller hooks 通常自动处理，显式列出更稳
pyside6_hidden = collect_submodules("PySide6")
shiboken_hidden = collect_submodules("shiboken6")

# whisperx/pyannote/torch
whisperx_hidden = collect_submodules("whisperx")
pyannote_hidden = collect_submodules("pyannote.audio")
torch_hidden = collect_submodules("torch")

# 配置和 workflow JSON 必须打包进去
extra_datas = [
    ("configs/default.yaml", "video_dub/configs"),
    ("tts/workflows/qwen3_voice_clone.api.json", "video_dub/tts/workflows"),
    (".env.example", "video_dub"),
    ("CLAUDE.md", "video_dub"),
]

a = Analysis(
    ["video_dub/gui/app.py"],
    pathex=[],
    binaries=[],
    datas=extra_datas,
    hiddenimports=video_dub_hidden + pyside6_hidden + shiboken_hidden + whisperx_hidden + pyannote_hidden + torch_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # dev deps
        "pytest", "ruff",
        # 已知不需要的
        "matplotlib", "IPython", "jupyter", "notebook",
        "tkinter",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="video-dub",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,   # GUI，不弹 console
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)