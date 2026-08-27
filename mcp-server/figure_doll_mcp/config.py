"""配置加载:从 YAML 读取,提供默认值。纯通用配置,不含本机路径。"""
from __future__ import annotations

import os
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "driver": {
        "host": "127.0.0.1",
        "port": 7860,
        "timeout_seconds": 30.0,
    },
    "mcp": {
        "sse_host": "127.0.0.1",
        "sse_port": 7861,
    },
    "pose": {
        "model_complexity": 1,
        "confidence_threshold": 0.5,
        "smoothing_alpha": 0.4,
        "mirror_left_right": False,
        "natural": 0.0,
        # 骨骼索引映射可在此覆盖(适配具体软件)
        "joint_map": {},
    },
    "pose_library": {
        # 姿态库目录(JSON 文件)
        "path": "pose-library",
    },
    "camera_presets": {
        "front": {"yaw": 0.0, "pitch": 0.0, "distance": 5.0},
        "back": {"yaw": 180.0, "pitch": 0.0, "distance": 5.0},
        "left": {"yaw": -90.0, "pitch": 0.0, "distance": 5.0},
        "right": {"yaw": 90.0, "pitch": 0.0, "distance": 5.0},
        "top": {"yaw": 0.0, "pitch": 90.0, "distance": 5.0},
    },
    "export": {
        "default_resolution": [1024, 768],
    },
}


def _merge(base: dict, override: dict) -> dict:
    """浅合并(嵌套 dict 递归)。"""
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | None = None) -> dict[str, Any]:
    """加载 YAML 配置;未指定/不存在则用默认值。"""
    cfg = DEFAULT_CONFIG
    if path and os.path.exists(path):
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                user = yaml.safe_load(f) or {}
            cfg = _merge(DEFAULT_CONFIG, user)
        except Exception:
            pass
    return cfg
