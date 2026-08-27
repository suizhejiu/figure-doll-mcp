"""Mock Driver —— 无 目标软件 环境下测试 MCP Server 全流程。

实现 docs/PROTOCOL.md 的 JSON-RPC(NDJSON over TCP),返回模拟结果。
用法:python tools/mock_Driver.py [port]
"""
from __future__ import annotations

import asyncio
import json
import sys


class MockDriver:
    def __init__(self):
        self.pose: dict = {"schema_version": 1, "joints": {}}

    def handle(self, method: str, params: dict) -> dict:
        if method == "ping":
            return {"ok": True, "status": "running"}
        if method == "is_running":
            return {"running": True}
        if method == "launch":
            return {"pid": 12345, "window_ready": True}
        if method == "connect":
            return {"pid": 12345}
        if method == "close":
            return {"ok": True}
        if method == "get_pose":
            return {"pose": self.pose}
        if method == "set_pose":
            self.pose = params.get("pose", {})
            return {"ok": True, "applied": True}
        if method == "adjust_pose":
            return {"ok": True}
        if method == "render_view":
            return {"path": params.get("path"), "method": "mock"}
        if method == "export_image":
            return {"path": params.get("path"), "method": "mock"}
        if method == "export_model":
            return {"path": params.get("path"), "method": "mock"}
        if method == "get_bone_hierarchy":
            return {"bones": []}
        if method in ("apply_hand_preset", "apply_foot_preset", "load_twd", "save_twd", "set_camera", "screenshot"):
            return {"ok": True}
        return {"error": {"code": -32601, "message": f"unknown method {method}"}}


async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, Driver: MockDriver) -> None:
    while True:
        line = await reader.readline()
        if not line:
            break
        try:
            msg = json.loads(line)
        except Exception:
            continue
        mid = msg.get("id")
        res = Driver.handle(msg.get("method", ""), msg.get("params", {}))
        if "error" in res:
            resp = {"id": mid, "error": res["error"]}
        else:
            resp = {"id": mid, "result": res}
        writer.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        await writer.drain()


async def main(host: str = "127.0.0.1", port: int = 7860) -> None:
    Driver = MockDriver()
    server = await asyncio.start_server(lambda r, w: handle_client(r, w, Driver), host, port)
    print(f"mock Driver listening on {host}:{port}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
    asyncio.run(main(port=port))
