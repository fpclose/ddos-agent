#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""闭环处置模块：把「检测到攻击」自动落成「防火墙丢弃」。

设计要点
--------
1. **白名单优先**：回环地址、本机全部网卡 IP、组播/广播地址永远不封。封错了
   本机或网关，整个演示环境立刻断网，这比误报严重得多。
2. **权限优雅降级**：非管理员运行时没法真的改防火墙，此时进入 "simulated"
   模式 —— 依然记录拦截状态、依然推送前端，只是不执行系统命令，把失败原因
   留在返回值里，绝不抛异常打断检测主流程。
3. **可回滚**：每条规则都记在内存表里，``unblock_ip`` 单条解封、``clear_all``
   全量清理。服务退出时由 app.py 调 ``clear_all``，避免演示完留一堆残留规则。
4. **幂等 + 线程安全**：重复封同一个 IP 直接返回 already，不会堆规则。
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import socket
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set

log = logging.getLogger("mitigator")

IS_WINDOWS = platform.system().lower().startswith("win")
RULE_PREFIX = "DDoS_Block_"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def is_admin() -> bool:
    """当前进程是否有权限改防火墙。"""
    try:
        if IS_WINDOWS:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())  # type: ignore[attr-defined]
        return os.geteuid() == 0  # type: ignore[attr-defined]
    except Exception:
        return False


def local_ip_addresses() -> Set[str]:
    """本机 IPv4 地址集合（UDP 探测 + 主机名解析，不做 DNS 等待）。"""
    ips: Set[str] = {"127.0.0.1", "::1", "0.0.0.0", "255.255.255.255"}
    for probe in ("223.5.5.5", "8.8.8.8", "1.1.1.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.settimeout(0.3)
                sock.connect((probe, 80))
                ips.add(sock.getsockname()[0])
                break
        except Exception:
            continue
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    return {ip for ip in ips if ip}


def default_gateway() -> Optional[str]:
    """尽力解析默认网关，用于白名单保护（拿不到就返回 None）。"""
    try:
        if IS_WINDOWS:
            out = subprocess.run(
                ["route", "print", "0.0.0.0"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "0.0.0.0" and parts[1] == "0.0.0.0":
                    return parts[2]
        else:
            out = subprocess.run(
                ["ip", "route", "show", "default"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            if "via" in out:
                return out.split("via")[1].split()[0]
    except Exception:
        pass
    return None


def _is_multicast_or_broadcast(ip: str) -> bool:
    if ip in ("255.255.255.255",):
        return True
    try:
        return 224 <= int(str(ip).split(".", 1)[0]) <= 239
    except (ValueError, IndexError):
        return False


class AutoMitigator:
    """把确认的攻击源 IP 落成系统防火墙丢弃规则。"""

    def __init__(
        self,
        enabled: bool = True,
        whitelist: Optional[Set[str]] = None,
        protect_gateway: bool = True,
        on_change: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._lock = threading.Lock()
        self.on_change = on_change

        self.whitelist: Set[str] = set(whitelist) if whitelist else set()
        self.whitelist |= local_ip_addresses()
        if protect_gateway:
            gw = default_gateway()
            if gw:
                self.whitelist.add(gw)

        self.admin = is_admin()
        # ip -> {ip, blocked_at, reason, engine, method, active}
        self.blocked: Dict[str, Dict[str, Any]] = {}
        self.total_blocked = 0
        log.info(
            "[mitigator] 初始化: enabled=%s admin=%s whitelist=%d 项",
            self.enabled, self.admin, len(self.whitelist),
        )

    # ------------------------------------------------------------------ #
    # 判定
    # ------------------------------------------------------------------ #
    def is_whitelisted(self, ip: str) -> bool:
        ip = str(ip or "").strip()
        if not ip:
            return True
        if ip in self.whitelist:
            return True
        if _is_multicast_or_broadcast(ip):
            return True
        # 回环段整体保护
        if ip.startswith("127."):
            return True
        return False

    # ------------------------------------------------------------------ #
    # 执行
    # ------------------------------------------------------------------ #
    def _rule_cmd(self, ip: str, add: bool) -> List[str]:
        name = f"{RULE_PREFIX}{ip}"
        if IS_WINDOWS:
            if add:
                return [
                    "netsh", "advfirewall", "firewall", "add", "rule",
                    f"name={name}", "dir=in", "action=block", f"remoteip={ip}",
                ]
            return ["netsh", "advfirewall", "firewall", "delete", "rule", f"name={name}"]
        if add:
            return ["iptables", "-I", "INPUT", "-s", ip, "-j", "DROP"]
        return ["iptables", "-D", "INPUT", "-s", ip, "-j", "DROP"]

    def _run(self, ip: str, add: bool) -> tuple[bool, str, str]:
        """返回 (成功?, 方式, 细节)。没有管理员权限时记为模拟。"""
        if not self.admin:
            return True, "simulated", "无管理员权限，仅记录模拟拦截状态"
        cmd = self._rule_cmd(ip, add)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
            if proc.returncode == 0:
                return True, ("netsh" if IS_WINDOWS else "iptables"), "ok"
            detail = (proc.stderr or proc.stdout or "").strip()[:200]
            return False, "failed", detail or f"returncode={proc.returncode}"
        except Exception as exc:
            return False, "failed", str(exc)[:200]

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def block(self, ip: str, reason: str = "", engine: str = "") -> Dict[str, Any]:
        """封禁一个源 IP。返回结构化结果，调用方不必捕获异常。"""
        ip = str(ip or "").strip()
        if not self.enabled:
            return {"ok": False, "ip": ip, "skipped": "mitigator_disabled"}
        if self.is_whitelisted(ip):
            return {"ok": False, "ip": ip, "skipped": "whitelisted"}

        with self._lock:
            existing = self.blocked.get(ip)
            if existing and existing.get("active"):
                return {"ok": True, "ip": ip, "already": True, "record": existing}

            ok, method, detail = self._run(ip, add=True)
            record = {
                "ip": ip,
                "blocked_at": _now_iso(),
                "reason": (reason or "")[:200],
                "engine": engine or "unknown",
                "method": method,
                "detail": detail,
                "active": bool(ok),
            }
            self.blocked[ip] = record
            if ok:
                self.total_blocked += 1
            else:
                log.warning("[mitigator] 封禁 %s 失败: %s", ip, detail)

        if self.on_change:
            try:
                self.on_change({"action": "block", "record": record})
            except Exception:
                pass
        return {"ok": ok, "ip": ip, "record": record}

    def unblock_ip(self, ip: str) -> Dict[str, Any]:
        ip = str(ip or "").strip()
        with self._lock:
            record = self.blocked.get(ip)
            if record is None:
                return {"ok": False, "ip": ip, "skipped": "not_blocked"}
            ok, method, detail = self._run(ip, add=False)
            record["active"] = False
            record["unblocked_at"] = _now_iso()
            record["unblock_detail"] = detail
            if not ok:
                log.warning("[mitigator] 解封 %s 失败: %s", ip, detail)

        if self.on_change:
            try:
                self.on_change({"action": "unblock", "record": record})
            except Exception:
                pass
        return {"ok": ok, "ip": ip, "record": record}

    def clear_all(self) -> Dict[str, Any]:
        """退出时清理全部临时规则（只清 active 的）。"""
        active_ips = [ip for ip, rec in self.blocked.items() if rec.get("active")]
        results = []
        for ip in active_ips:
            results.append(self.unblock_ip(ip))
        log.info("[mitigator] 清理完成: %d 条规则", len(active_ips))
        return {"cleared": len(active_ips), "results": results}

    def set_enabled(self, enabled: bool) -> Dict[str, Any]:
        self.enabled = bool(enabled)
        if self.on_change:
            try:
                self.on_change({"action": "toggle", "enabled": self.enabled})
            except Exception:
                pass
        return {"enabled": self.enabled}

    # ------------------------------------------------------------------ #
    def blocked_list(self, active_only: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self.blocked.values())
        if active_only:
            items = [r for r in items if r.get("active")]
        return sorted(items, key=lambda r: r.get("blocked_at", ""), reverse=True)

    def status_snapshot(self) -> Dict[str, Any]:
        """给前端一次性拿全：开关/模式/计数 + 当前生效的拦截列表。"""
        data = self.stats()
        data["blocked"] = self.blocked_list(active_only=True)[:50]
        return data

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            active = sum(1 for r in self.blocked.values() if r.get("active"))
            total = len(self.blocked)
        return {
            "enabled": self.enabled,
            "admin": self.admin,
            "mode": "real" if self.admin else "simulated",
            "active_blocks": active,
            "remembered_ips": total,
            "total_blocked": self.total_blocked,
            "whitelist_size": len(self.whitelist),
            "platform": "windows" if IS_WINDOWS else "linux",
        }
