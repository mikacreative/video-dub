"""ComfyUI HTTP client。

API 概要（ComfyUI /server.py）:
- POST /prompt        提交 workflow graph，body = {"prompt": {...}, "client_id": "..."}
                       返回 {"prompt_id": "..."}
- GET  /history/<id>  查询 prompt 的执行历史
                       返回 {"<id>": {"outputs": {...节点输出...}, "status": {...}}}
- GET  /queue         看当前队列
- GET  /system_stats  健康检查

注意：ComfyUI 的 output 节点（如 SaveAudioWithPath）会把文件写到 folder_path/filename，
      不会通过 HTTP 返回文件内容。客户端需要自己读文件系统。
"""

from __future__ import annotations

import json
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


class ComfyUIError(Exception):
    """ComfyUI 调用错误。"""


@dataclass
class ComfyUIResult:
    success: bool
    output_files: list[Path] = field(default_factory=list)
    prompt_id: str = ""
    error: str | None = None
    raw_history: dict | None = None


class ComfyUIClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def health_check(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/system_stats", timeout=3)
            return r.ok
        except requests.RequestException:
            return False

    def submit(self, prompt_graph: dict[str, Any], client_id: str = "video-dub") -> str:
        """提交 prompt，返回 prompt_id。"""
        try:
            r = self.session.post(
                f"{self.base_url}/prompt",
                json={"prompt": prompt_graph, "client_id": client_id},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise ComfyUIError(f"无法连接 ComfyUI ({self.base_url}): {e}") from e

        if r.status_code != 200:
            raise ComfyUIError(f"ComfyUI 提交失败 [{r.status_code}]: {r.text[:500]}")

        try:
            data = r.json()
        except json.JSONDecodeError as e:
            raise ComfyUIError(f"ComfyUI 返回非 JSON: {r.text[:200]}") from e

        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"ComfyUI 返回无 prompt_id: {data}")

        # node_errors 可能存在（如 workflow 节点缺值）
        if "node_errors" in data and data["node_errors"]:
            raise ComfyUIError(f"workflow 节点错误: {data['node_errors']}")

        return prompt_id

    def get_history(self, prompt_id: str) -> dict | None:
        """查询 prompt 历史，未完成返回 None。"""
        try:
            r = self.session.get(
                f"{self.base_url}/history/{urllib.parse.quote(prompt_id)}",
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise ComfyUIError(f"查询历史失败: {e}") from e

        if r.status_code != 200:
            return None
        try:
            data = r.json()
        except json.JSONDecodeError:
            return None
        return data.get(prompt_id)

    def queue_state(self, prompt_id: str) -> str:
        """我们的 prompt 在队列里的状态: running / pending / absent。

        absent 意味着它要么还没入队，要么已经跑完（去查 history）。
        """
        try:
            r = self.session.get(f"{self.base_url}/queue", timeout=self.timeout)
            data = r.json()
        except (requests.RequestException, json.JSONDecodeError):
            return "absent"
        for key, state in (("queue_running", "running"), ("queue_pending", "pending")):
            for item in data.get(key, []):
                # 队列条目形如 [number, prompt_id, graph, ...]
                if len(item) > 1 and item[1] == prompt_id:
                    return state
        return "absent"

    def poll(
        self,
        prompt_id: str,
        timeout: float = 600.0,
        interval: float = 2.0,
        on_progress: Any = None,
    ) -> ComfyUIResult:
        """轮询直到完成或超时。返回 ComfyUIResult，包含输出文件列表。

        判定完成的依据：history 里有 status.status_str == "success" 或 "error"。

        timeout 只约束「真正执行」的时长：这个 ComfyUI 是多项目共用的，我们的
        prompt 可能长时间排在别人的任务后面，那段等待不该算进超时。
        """
        start = time.time()
        queued_s = 0.0
        while True:
            history = self.get_history(prompt_id)
            if history is not None:
                status = history.get("status", {})
                status_str = status.get("status_str", "")
                if status_str == "success":
                    outputs = self._extract_outputs(history)
                    return ComfyUIResult(
                        success=True, output_files=outputs, prompt_id=prompt_id,
                        raw_history=history,
                    )
                if status_str == "error":
                    return ComfyUIResult(
                        success=False, prompt_id=prompt_id,
                        error=str(history.get("status", {})),
                        raw_history=history,
                    )

            if self.queue_state(prompt_id) == "pending":
                queued_s += interval  # 排队等待，不计入超时

            elapsed = time.time() - start - queued_s
            if elapsed >= timeout:
                return ComfyUIResult(
                    success=False, prompt_id=prompt_id,
                    error=f"timeout after {timeout}s of execution"
                          + (f" (另有 {queued_s:.0f}s 在排队)" if queued_s else ""),
                )

            if on_progress:
                on_progress(elapsed, timeout)
            time.sleep(interval)

    def _extract_outputs(self, history: dict) -> list[Path]:
        """从 history.outputs 里提取所有输出文件路径。"""
        outputs: list[Path] = []
        for node_id, node_out in history.get("outputs", {}).items():
            # SaveAudio 系列节点输出形如:
            # {"audio": [{"filename": "...", "subfolder": "...", "type": "..."}]}
            # 或者 SaveAudioWithPath 直接写文件，outputs 里可能没文件名，需要看 filename hint
            audios = node_out.get("audio", [])
            if isinstance(audios, list):
                for a in audios:
                    fname = a.get("filename")
                    sub = a.get("subfolder", "")
                    if fname:
                        outputs.append(Path(sub) / fname if sub else Path(fname))
            # 兼容：有些节点直接给 filenames
            for f in node_out.get("filenames", []):
                outputs.append(Path(f))
        return outputs


def submit_and_wait(
    client: ComfyUIClient,
    prompt_graph: dict[str, Any],
    timeout: float = 600.0,
    on_progress: Any = None,
) -> ComfyUIResult:
    """便捷函数：提交 + 轮询。"""
    prompt_id = client.submit(prompt_graph)
    return client.poll(prompt_id, timeout=timeout, on_progress=on_progress)