"""共享测试夹具。"""


class FakeCtx:
    """只提供 .log 的最小 JobContext 替身，供纯函数单测使用。"""

    def __init__(self):
        self.logs: list[str] = []

    def log(self, msg: str) -> None:
        self.logs.append(msg)
