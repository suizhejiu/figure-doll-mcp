"""驱动适配层 JSON-RPC 客户端(NDJSON over TCP)。协议见 docs/PROTOCOL.md。

适配层负责把"规范姿态"落实到具体 3D 软件。本文件是纯协议客户端,
与具体软件解耦;使用者按 PROTOCOL 实现一个适配层服务即可。
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Optional

log = logging.getLogger("figure_doll_mcp.driver")


class DriverError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class DriverClient:
    """TCP NDJSON JSON-RPC 客户端,连接驱动适配层。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 7860, timeout: float = 30.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._seq = 0
        self._pending: dict[int, asyncio.Future] = {}

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(self.host, self.port)
        asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            while self._writer is not None:
                line = await self._reader.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line.decode("utf-8", "replace"))
                except Exception:
                    continue
                rid = msg.get("id")
                if rid in self._pending:
                    fut = self._pending.pop(rid)
                    if not fut.done():
                        fut.set_result(msg)
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(DriverError(-32000, "connection closed"))
            self._pending.clear()

    async def call(self, method: str, params: Optional[dict] = None) -> Any:
        if self._writer is None:
            raise DriverError(-32000, "driver not connected")
        self._seq += 1
        rid = self._seq
        req = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        self._writer.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        await self._writer.drain()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            resp = await asyncio.wait_for(fut, timeout=self.timeout)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            raise DriverError(-32000, f"driver timeout: {method}")
        if "error" in resp:
            err = resp["error"]
            raise DriverError(int(err.get("code", -32603)), str(err.get("message", "")))
        return resp.get("result")

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            await self._writer.wait_closed()
            self._writer = None
        self._reader = None
