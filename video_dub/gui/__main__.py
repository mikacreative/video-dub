"""GUI 启动入口：python -m video_dub.gui"""
from __future__ import annotations

import sys

from video_dub.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
