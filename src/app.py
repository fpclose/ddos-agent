#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段五：FastAPI 后端 + WebSocket 实时推送 + 白盒归因大屏服务。

把阶段四的抓包引擎包装成 HTTP/WebSocket 服务，并托管 ``web/index.html``。

三个关键设计
------------
1. **跨线程桥接**
   ``LiveDDoSSniffer.on_window_processed`` 运行在抓包引擎自己的后台线程里，
   而 WebSocket 广播必须发生在 uvicorn 的 asyncio 事件循环里。直接调用
   ``await ws.send_text()`` 会抛 ``RuntimeError: no running event loop``。
   本模块在 lifespan 里捕获事件循环，回调里统一用
   ``asyncio.run_coroutine_threadsafe`` 投递协程，实现线程安全广播。

2. **告警缓存**
   ``collections.deque(maxlen=200)`` 保存最近 200 条告警，前端刷新页面后
   通过 ``GET /api/alerts`` 回填，不会丢历史。deque 写操作由 threading.Lock
   保护，因为写发生在抓包线程、读发生在事件循环。

3. **阻塞操作的线程池隔离**
   ``LiveDDoSSniffer()`` 初始化要加载 LightGBM + TreeExplainer（约 2.5 s），
   ``start()`` 还会 sleep 0.4 s 等底层 socket 就绪。这些都通过
   ``asyncio.to_thread`` 丢到线程池，否则会把整个事件循环卡死、WebSocket 掉线。

用法
----
    python src/app.py                       # 默认 0.0.0.0:8000
    python src/app.py --port 9000 --reload
    uvicorn src.app:app --host 0.0.0.0 --port 8000

接口
----
    GET  /                         前端大屏
    GET  /api/interfaces           本机网卡列表
    GET  /api/status               监控状态
    GET  /api/alerts               最近 200 条历史告警
    POST /api/sniffer/start        {iface, threshold}
    POST /api/sniffer/stop
    POST /api/sniffer/threshold    {value}
    WS   /ws/realtime              窗口统计 + 告警实时推送
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

# 项目内模块
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from live_sniffer import DEFAULT_THRESHOLD, LiveDDoSSniffer, list_interfaces  # noqa: E402
from mitigator import AutoMitigator  # noqa: E402

WEB_DIR = PROJECT_ROOT / "web"
INDEX_HTML = WEB_DIR / "index.html"
ALERT_CACHE_SIZE = 200
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# WebSocket 连接管理
# --------------------------------------------------------------------------- #
class ConnectionManager:
    """维护所有已连接的 WebSocket 客户端，并向它们广播 JSON。"""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.discard(websocket)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        """向所有在线客户端推送同一份 JSON，失败的连接自动剔除。"""
        if not self._clients:
            return
        text = json.dumps(payload, ensure_ascii=False, default=str)
        dead: List[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_text(text)
            except Exception:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)


# --------------------------------------------------------------------------- #
# 抓包控制器（单例）
# --------------------------------------------------------------------------- #
class SnifferController:
    """把阶段四的检测引擎封装成可被 HTTP 控制的服务对象。"""

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._io_lock = asyncio.Lock()
        self._alert_lock = threading.Lock()

        self.manager = ConnectionManager()
        self.sniffer: Optional[LiveDDoSSniffer] = None
        self.iface: Optional[str] = None
        self.target_ip: Optional[str] = None
        self.threshold: float = DEFAULT_THRESHOLD
        self.started_at: Optional[str] = None
        self.last_stats: Optional[Dict[str, Any]] = None
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=ALERT_CACHE_SIZE)
        self.last_error: Optional[str] = None
        # 自动阻断：确认攻击后异步落防火墙规则，不阻塞窗口处理
        self.mitigator = AutoMitigator(enabled=True, on_change=self._on_mitigator_change)
        self._block_inflight: Set[str] = set()
        self._block_lock = threading.Lock()
        # stop() 之后 sniffer 对象被释放，累计统计在这里留一份快照
        self.last_totals: Dict[str, int] = {
            "total_windows": 0,
            "total_alerts": 0,
            "total_packets": 0,
            "total_flows": 0,
        }

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #
    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """记录 uvicorn 的事件循环，供子线程投递协程。"""
        self._loop = loop

    def _dispatch(self, payload: Dict[str, Any]) -> None:
        """从任意线程安全地把广播任务投递到事件循环。"""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.manager.broadcast(payload), loop)
        except RuntimeError:
            # 事件循环正在关闭，丢弃本次推送即可
            pass

    # ------------------------------------------------------------------ #
    # 阶段四回调（运行在抓包引擎的子线程里！）
    # ------------------------------------------------------------------ #
    def on_window_processed(self, window_stats: Dict[str, Any], alerts: List[Dict[str, Any]]) -> None:
        self.last_stats = window_stats
        if alerts:
            with self._alert_lock:
                for alert in alerts:
                    self.alerts.append(alert)
        # 拦截数量以 mitigator 的实时状态为准
        try:
            window_stats["blocked_ips_count"] = self.mitigator.stats()["active_blocks"]
        except Exception:
            pass
        self._dispatch(
            {
                "type": "window",
                "stats": window_stats,
                "alerts": alerts,
                "status": self.status(),
                "mitigator": self.mitigator.status_snapshot(),
            }
        )

    # ------------------------------------------------------------------ #
    # 自动阻断（回调运行在抓包线程，必须异步执行系统命令）
    # ------------------------------------------------------------------ #
    def _on_mitigator_change(self, event: Dict[str, Any]) -> None:
        self._dispatch({"type": "mitigator", "event": event, "stats": self.mitigator.status_snapshot()})

    def on_confirm_attack(self, src_ip: str, engine: str, alert_id: str) -> None:
        """双引擎确认攻击后的回调，交给后台线程执行防火墙命令。"""
        src_ip = str(src_ip or "").strip()
        if not src_ip or not self.mitigator.enabled:
            return
        with self._block_lock:
            if src_ip in self._block_inflight:
                return
            self._block_inflight.add(src_ip)

        def _worker() -> None:
            try:
                self.mitigator.block(src_ip, reason=f"{engine} confirmed", engine=engine)
            finally:
                with self._block_lock:
                    self._block_inflight.discard(src_ip)

        threading.Thread(target=_worker, name=f"block-{src_ip}", daemon=True).start()

    # ------------------------------------------------------------------ #
    # 控制
    # ------------------------------------------------------------------ #
    async def start(
        self,
        iface: Optional[str],
        threshold: float,
        include_local_src: bool = False,
        target_ip: Optional[str] = None,
    ) -> Dict[str, Any]:
        async with self._io_lock:
            await self._stop_unlocked()

            def _build() -> LiveDDoSSniffer:
                return LiveDDoSSniffer(
                    iface=iface,
                    threshold=threshold,
                    on_window_processed=self.on_window_processed,
                    on_confirm_attack=self.on_confirm_attack,
                    target_ip=target_ip,
                    include_local_src=include_local_src,
                )

            # 初始化要加载模型和 TreeExplainer，必须离开事件循环
            sniffer = await asyncio.to_thread(_build)
            try:
                await asyncio.to_thread(sniffer.start)
            except Exception:
                # 启动失败时把对象丢掉，避免半初始化状态残留
                try:
                    await asyncio.to_thread(sniffer.stop, 2.0, False)
                except Exception:
                    pass
                raise

            self.sniffer = sniffer
            self.iface = iface
            self.target_ip = target_ip
            self.threshold = threshold
            self.started_at = _now_iso()
            self.last_error = None

        status = self.status()
        await self.manager.broadcast({"type": "status", "status": status})
        return status

    async def stop(self) -> Dict[str, Any]:
        async with self._io_lock:
            await self._stop_unlocked()
        status = self.status()
        await self.manager.broadcast({"type": "status", "status": status})
        return status

    async def _stop_unlocked(self) -> None:
        sniffer = self.sniffer
        if sniffer is None:
            return
        # 先把累计统计冻结下来，否则 stop 后前端会看到"窗口数归零"
        self.last_totals = {
            "total_windows": int(getattr(sniffer, "total_windows", 0)),
            "total_alerts": int(getattr(sniffer, "total_alerts", 0)),
            "total_packets": int(getattr(sniffer, "total_packets", 0)),
            "total_flows": int(getattr(sniffer, "total_flows", 0)),
        }
        self.sniffer = None  # 先摘掉引用，避免重复 stop
        try:
            await asyncio.to_thread(sniffer.stop, 5.0, True)
        except Exception as exc:  # 停止失败不应阻塞服务
            self.last_error = f"停止抓包时出错: {exc}"

    async def set_threshold(self, value: float) -> Dict[str, Any]:
        self.threshold = float(value)
        if self.sniffer is not None:
            self.sniffer.set_threshold(self.threshold)
        status = self.status()
        await self.manager.broadcast({"type": "config", "threshold": self.threshold, "status": status})
        return status

    # ------------------------------------------------------------------ #
    def recent_alerts(self) -> List[Dict[str, Any]]:
        with self._alert_lock:
            return list(self.alerts)

    def clear_alerts(self) -> int:
        with self._alert_lock:
            count = len(self.alerts)
            self.alerts.clear()
        return count

    def status(self) -> Dict[str, Any]:
        sniffer = self.sniffer
        with self._alert_lock:
            cached = len(self.alerts)
        totals = self.last_totals
        if sniffer is not None:
            totals = {
                "total_windows": int(getattr(sniffer, "total_windows", 0)),
                "total_alerts": int(getattr(sniffer, "total_alerts", 0)),
                "total_packets": int(getattr(sniffer, "total_packets", 0)),
                "total_flows": int(getattr(sniffer, "total_flows", 0)),
            }
        return {
            "running": sniffer is not None,
            "iface": self.iface,
            "target_ip": self.target_ip,
            "threshold": self.threshold,
            "started_at": self.started_at,
            "total_windows": totals["total_windows"],
            "total_alerts": totals["total_alerts"],
            "total_packets": totals["total_packets"],
            "total_flows": totals["total_flows"],
            "cached_alerts": cached,
            "clients": self.manager.client_count,
            "last_window": self.last_stats,
            "last_error": self.last_error,
            "mitigator": self.mitigator.stats(),
            "server_time": _now_iso(),
        }


controller = SnifferController()


# --------------------------------------------------------------------------- #
# 请求模型
# --------------------------------------------------------------------------- #
class StartRequest(BaseModel):
    iface: Optional[str] = None
    threshold: float = Field(default=DEFAULT_THRESHOLD, gt=0.0, lt=1.0)
    target_ip: Optional[str] = None
    # 调试用：规则统计时是否把本机出站流也算进来（默认过滤，见 live_sniffer 说明）
    include_local_src: bool = False


class MitigatorToggleRequest(BaseModel):
    enabled: bool


class UnblockRequest(BaseModel):
    ip: str


class ThresholdRequest(BaseModel):
    value: float = Field(..., gt=0.0, lt=1.0)


# --------------------------------------------------------------------------- #
# FastAPI 应用
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时记录事件循环，关闭时安全停止抓包。"""
    controller.bind_loop(asyncio.get_running_loop())
    print(f"[app] 服务启动，大屏地址 http://127.0.0.1:{DEFAULT_PORT}/")
    try:
        yield
    finally:
        async with controller._io_lock:
            await controller._stop_unlocked()
        # 退出时清掉所有临时防火墙规则，别把演示机的网络封死
        try:
            controller.mitigator.clear_all()
        except Exception as exc:
            print(f"[app] 清理防火墙规则时出错: {exc}")
        print("[app] 服务已关闭，抓包线程已停止，拦截规则已清理")


app = FastAPI(
    title="基于Python的DDoS流量检测系统",
    description="LightGBM + TreeSHAP 实时 DDoS 检测与白盒归因（阶段五）",
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------- 页面 ------------------------------- #
@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail=f"前端文件不存在: {INDEX_HTML}")
    return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


# ------------------------------- 查询 ------------------------------- #
@app.get("/api/interfaces")
async def api_interfaces() -> Dict[str, Any]:
    """返回本机网卡列表，供前端下拉框选择。"""
    try:
        items = await asyncio.to_thread(list_interfaces)
        return {"interfaces": items, "count": len(items), "default": controller.iface}
    except Exception as exc:
        return JSONResponse(
            status_code=200,
            content={
                "interfaces": [],
                "count": 0,
                "error": str(exc),
                "hint": "Windows 请安装 Npcap（勾选 WinPcap API-compatible Mode）",
            },
        )


@app.get("/api/status")
async def api_status() -> Dict[str, Any]:
    return controller.status()


@app.get("/api/alerts")
async def api_alerts(limit: int = 200) -> Dict[str, Any]:
    """最近的历史告警（供前端刷新后回填）。"""
    items = controller.recent_alerts()
    limit = max(1, min(int(limit), ALERT_CACHE_SIZE))
    return {"alerts": items[-limit:], "total": len(items), "capacity": ALERT_CACHE_SIZE}


@app.delete("/api/alerts")
async def api_clear_alerts() -> Dict[str, Any]:
    removed = controller.clear_alerts()
    await controller.manager.broadcast({"type": "alerts_cleared"})
    return {"removed": removed}


# ------------------------------- 控制 ------------------------------- #
@app.post("/api/sniffer/start")
async def api_start(body: StartRequest) -> Dict[str, Any]:
    try:
        status = await controller.start(
            body.iface, body.threshold, body.include_local_src, body.target_ip
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"启动抓包失败: {exc}") from exc
    return {"ok": True, "status": status}


@app.post("/api/sniffer/stop")
async def api_stop() -> Dict[str, Any]:
    status = await controller.stop()
    return {"ok": True, "status": status}


@app.post("/api/sniffer/threshold")
async def api_threshold(body: ThresholdRequest) -> Dict[str, Any]:
    status = await controller.set_threshold(body.value)
    return {"ok": True, "status": status}


# ---------------------------- 自动阻断控制 ---------------------------- #
@app.post("/api/mitigator/toggle")
async def api_mitigator_toggle(body: MitigatorToggleRequest) -> Dict[str, Any]:
    result = controller.mitigator.set_enabled(body.enabled)
    snapshot = controller.mitigator.status_snapshot()
    await controller.manager.broadcast({"type": "mitigator", "stats": snapshot})
    return {"ok": True, **result, "stats": snapshot}


@app.get("/api/mitigator/blocked")
async def api_mitigator_blocked() -> Dict[str, Any]:
    return {
        "blocked": controller.mitigator.blocked_list(),
        "stats": controller.mitigator.stats(),
    }


@app.post("/api/mitigator/unblock")
async def api_mitigator_unblock(body: UnblockRequest) -> Dict[str, Any]:
    result = controller.mitigator.unblock_ip(body.ip)
    snapshot = controller.mitigator.status_snapshot()
    await controller.manager.broadcast({"type": "mitigator", "stats": snapshot})
    return {"ok": bool(result.get("ok")), **result, "stats": snapshot}


# ----------------------------- WebSocket ----------------------------- #
@app.websocket("/ws/realtime")
async def ws_realtime(websocket: WebSocket) -> None:
    await controller.manager.connect(websocket)
    try:
        # 首帧把当前状态与最近告警灌给新连上的客户端，避免白屏
        await websocket.send_text(
            json.dumps(
                {
                    "type": "hello",
                    "status": controller.status(),
                    "recent_alerts": controller.recent_alerts()[-50:],
                },
                ensure_ascii=False,
                default=str,
            )
        )
        while True:
            # 前端定时发 ping 保活；这里只需要读，内容不解析
            await websocket.receive_text()
    except WebSocketDisconnect:
        controller.manager.disconnect(websocket)
    except Exception:
        controller.manager.disconnect(websocket)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    import uvicorn

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="阶段五: DDoS 检测大屏（FastAPI + WebSocket）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="监听地址")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="监听端口")
    parser.add_argument("--reload", action="store_true", help="开发模式热重载")
    args = parser.parse_args(argv)

    print("=" * 78)
    print("基于Python的DDoS流量检测系统 —— 可视化大屏")
    print("=" * 78)
    print(f"  页面地址 : http://127.0.0.1:{args.port}/")
    print(f"  接口文档 : http://127.0.0.1:{args.port}/docs")
    print(f"  WebSocket: ws://127.0.0.1:{args.port}/ws/realtime")
    print("  提示     : 先在页面上选择网卡并点击「启动监控」；")
    print("             Windows 需管理员权限 + Npcap。")
    print("=" * 78)

    uvicorn.run(
        "app:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
