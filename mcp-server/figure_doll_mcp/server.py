"""FigureDoll MCP Server —— 核心工具 + 姿态库管理。

运行:
  python -m figure_doll_mcp.server            # stdio(默认)
  python -m figure_doll_mcp.server --sse      # SSE
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import sys
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

from .config import load_config
from .joints import DEFAULT_JOINT_MAP, normalize_pose
from . import math3d
from .pose_library import PoseLibrary
from .protocol import DriverClient, DriverError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("figure_doll_mcp.server")


class AppContext:
    """全局应用上下文:驱动连接 + 姿态库 + 姿态估计器(懒加载)。"""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        d = config["driver"]
        self.driver = DriverClient(d["host"], d["port"], float(d.get("timeout_seconds", 30.0)))
        self.library = PoseLibrary(config["pose_library"]["path"], synonyms=config.get("pose", {}).get("synonyms"))
        self._connected = False
        self._estimator: Any = None

    def get_estimator(self) -> Any:
        if self._estimator is None:
            from .pose_estimation import PoseEstimator  # 延迟导入,避免 mediapipe 拖慢启动

            p = self.config.get("pose", {})
            self._estimator = PoseEstimator(
                model_complexity=int(p.get("model_complexity", 1)),
                confidence_threshold=float(p.get("confidence_threshold", 0.5)),
                smoothing_alpha=float(p.get("smoothing_alpha", 0.4)),
                mirror_left_right=bool(p.get("mirror_left_right", False)),
            )
        return self._estimator

    async def ensure_driver(self) -> DriverClient:
        if not self._connected:
            await self.driver.connect()
            self._connected = True
        return self.driver

    async def close(self) -> None:
        try:
            await self.driver.close()
        except Exception:
            pass
        self._connected = False

    async def apply_pose(self, pose: dict) -> Any:
        """把规范 Pose 转四元数,经驱动应用。"""
        joint_map = {**DEFAULT_JOINT_MAP, **self.config.get("pose", {}).get("joint_map", {})}
        quats = _pose_to_quats(pose, joint_map)
        driver = await self.ensure_driver()
        return await driver.call("set_pose", {"quats": quats})


def _err(e: Exception) -> str:
    return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)


def _pose_to_quats(pose: dict, joint_map: dict[str, int]) -> dict[int, list[float]]:
    """把规范 Pose(关节名 → euler_deg/quaternion)转成 {骨骼索引: [x,y,z,w]}。

    注意四元数顺序:math3d/规范用 [w,x,y,z],目标软件按 [x,y,z,w](与 math3d 相反)。
    """
    quats: dict[int, list[float]] = {}
    for name, joint in pose["joints"].items():
        idx = joint_map.get(name)
        if idx is None:
            raise ValueError(f"关节 {name!r} 尚未配置骨骼索引(见 config pose.joint_map)")
        q = math3d.euler_to_quat(joint["euler_deg"]) if "euler_deg" in joint else joint["quaternion"]
        quats[idx] = [q[1], q[2], q[3], q[0]]  # [w,x,y,z] → [x,y,z,w]
    return quats


def _handle_errors(fn):
    """统一捕获工具异常,返回 {"ok": false, "error": ...} JSON。"""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except Exception as e:
            log.exception("%s failed", fn.__name__)
            return _err(e)

    return wrapper


def create_server(config: dict[str, Any]) -> MCPServer:
    ctx = AppContext(config)
    mcp = MCPServer(
        name="figure-doll-mcp",
        title="3D 人偶姿态控制",
        description="AI 驱动的 3D 人偶姿态控制:设姿态、图片/关键词匹配姿态、姿态库、渲染导出。",
        version="0.1.0",
        instructions=(
            "这是控制 3D 人偶的 MCP 服务。"
            "常用流程:用 match_pose_from_image 或 match_pose_from_keywords 得到姿态,"
            "再用 adjust_pose 微调。"
        ),
    )

    @mcp.tool(description="设置人偶姿态。joint_params 为 {关节名: {\"euler_deg\":[x,y,z]} 或 {\"quaternion\":[w,x,y,z]}} 的字典。关节名见:pelvis/spine1/spine2/neck/head/legR_hip/legR_knee/legR_ankle/legL_hip/legL_knee/legL_ankle/chest/armR_shoulder/armR_elbow/armL_shoulder/armL_elbow")
    @_handle_errors
    async def set_pose(joint_params: dict[str, Any]) -> str:
        pose = normalize_pose({"joints": joint_params})
        res = await ctx.apply_pose(pose)
        return json.dumps({"ok": True, "applied": res.get("patched"), "joints": list(pose["joints"].keys())}, ensure_ascii=False)

    @mcp.tool(description="从预设姿态库按名称加载姿态模板")
    @_handle_errors
    async def load_pose_template(template_name: str) -> str:
        tpl = ctx.library.get_template(template_name)
        if tpl is None:
            return _err(ValueError(f"姿态模板不存在:{template_name},可用:{ctx.library.list_templates()}"))
        res = await ctx.apply_pose(tpl["pose"])
        return json.dumps({"ok": True, "template": template_name, "applied": res.get("patched")}, ensure_ascii=False)

    @mcp.tool(description="从真人/二次元图片识别姿态并应用(MediaPipe 姿态估计)。natural 为自然度 0-1,>0 时姿态更放松(默认 0=严格还原)")
    @_handle_errors
    async def match_pose_from_image(image_path: str, natural: float = 0.0) -> str:
        if not os.path.exists(image_path):
            return _err(FileNotFoundError(f"图片不存在:{image_path}"))
        est = ctx.get_estimator()
        r = est.estimate_image_quats(image_path, natural=float(natural))
        driver = await ctx.ensure_driver()
        res = await driver.call("apply_pose_quats", {
            "quats": r["quats"], "translations": r.get("translations")})
        return json.dumps({"ok": True, "quats": r["quats"],
                           "translations": r.get("translations"),
                           "joints_deg": r.get("joints_deg"),
                           "natural": natural,
                           "applied": res.get("patched")}, ensure_ascii=False)

    @mcp.tool(description="按关键词(如\"奔跑\"\"出拳\")匹配预设姿态库并应用")
    @_handle_errors
    async def match_pose_from_keywords(keywords: str) -> str:
        hit = ctx.library.match_keywords(keywords)
        if hit is None:
            return _err(ValueError(f"未匹配到关键词 {keywords!r} 的姿态,可先 save_pose_template 入库"))
        name, tpl = hit
        res = await ctx.apply_pose(tpl["pose"])
        return json.dumps({"ok": True, "template": name, "pose": tpl["pose"], "applied": res.get("patched")}, ensure_ascii=False)

    @mcp.tool(description="微调人偶姿态。adjustments 为 {关节名: {\"euler_deg\":[增量dx,dy,dz]}} 的增量字典")
    @_handle_errors
    async def adjust_pose(adjustments: dict[str, Any]) -> str:
        driver = await ctx.ensure_driver()
        res = await driver.call("adjust_pose", {"adjustments": adjustments})
        return json.dumps({"ok": True, "result": res}, ensure_ascii=False)

    @mcp.tool(description="渲染并导出 PNG。angle 为预设名(front/back/left/right/top)或 {yaw,pitch,distance};resolution 为 [宽,高]")
    @_handle_errors
    async def render_view(angle: Any, output_path: str, resolution: Optional[list[int]] = None) -> str:
        presets = ctx.config.get("camera_presets", {})
        if isinstance(angle, str):
            if angle not in presets:
                return _err(ValueError(f"未知相机预设 {angle!r},可选:{list(presets)}"))
            cam = presets[angle]
        elif isinstance(angle, dict):
            cam = {
                "yaw": float(angle.get("yaw", 0.0)),
                "pitch": float(angle.get("pitch", 0.0)),
                "distance": float(angle.get("distance", 5.0)),
            }
        else:
            return _err(ValueError("angle 必须是预设名或 {yaw,pitch,distance} 字典"))
        if resolution:
            res = {"w": int(resolution[0]), "h": int(resolution[1])}
        else:
            d = ctx.config.get("export", {}).get("default_resolution", [1024, 768])
            res = {"w": int(d[0]), "h": int(d[1])}
        driver = await ctx.ensure_driver()
        r = await driver.call("render_view", {"camera": cam, "resolution": res, "path": output_path})
        return json.dumps({"ok": True, "path": r.get("path", output_path), "camera": cam}, ensure_ascii=False)

    @mcp.tool(description="导出人偶模型文件")
    @_handle_errors
    async def export_model(format: str, path: str) -> str:
        driver = await ctx.ensure_driver()
        r = await driver.call("export_model", {"format": format, "path": path})
        return json.dumps({"ok": True, "path": r.get("path", path), "format": format}, ensure_ascii=False)

    @mcp.tool(description="读取人偶当前姿态")
    @_handle_errors
    async def get_pose() -> str:
        driver = await ctx.ensure_driver()
        r = await driver.call("get_pose", {})
        return json.dumps({"ok": True, "pose": r.get("pose", r)}, ensure_ascii=False)

    @mcp.tool(description="把当前姿态以关键词入库(自定义姿态),之后可用 match_pose_from_keywords 匹配")
    @_handle_errors
    async def save_pose_template(name: str, keywords: list[str]) -> str:
        driver = await ctx.ensure_driver()
        r = await driver.call("get_pose", {})
        pose = r.get("pose", r)
        saved = ctx.library.save_pose(name, pose, keywords)
        return json.dumps({"ok": True, "template": saved, "keywords": keywords}, ensure_ascii=False)

    @mcp.tool(description="列出姿态库中所有模板名")
    @_handle_errors
    async def list_pose_templates() -> str:
        return json.dumps({"ok": True, "templates": ctx.library.list_templates()}, ensure_ascii=False)

    mcp._app_context = ctx  # type: ignore[attr-defined]
    return mcp


def main(argv: Optional[list[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    transport = "stdio"
    if "--sse" in argv:
        transport = "sse"
    config = load_config()
    mcp = create_server(config)
    if transport == "sse":
        c = config["mcp"]
        mcp.run("sse", host=c.get("sse_host", "127.0.0.1"), port=int(c.get("sse_port", 7861)))
    else:
        mcp.run("stdio")


if __name__ == "__main__":
    main()
