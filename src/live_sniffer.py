#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段四：Scapy 纯单向入向抓包 + 12 维流聚合 + 双引擎检测 + 自动阻断联动。

整改背景
--------
之前用 16 维双向流（前后向包数、回包比等）。导师指出：DDoS 攻击流量本身不维护
连接状态，检测侧不应该依赖"对方会不会回包"。本版改为**纯单向入向聚合** ——
只统计发往目标（或本机）方向的包，不再维护任何反向状态。

12 维特征与 ``data_cleaner.py`` 的契约逐字段一致，计算公式也是同一套：

    fwd_pkts_s = tot_fwd_pkts / (flow_duration / 1e6)
    fwd_byts_s = totlen_fwd_pkts / (flow_duration / 1e6)

单向带来的新问题与对策
----------------------
单向流拿不到"回包"这个信号，正常业务和洪泛在单流层面更难分。因此配合两层机制：

1. **模型层**：保留 ``min_packets_for_model>=3``（滤掉碎片）、零载荷不送模型、
   连续 2 个窗口确认、单 IP 单窗口至少 3 条才算命中；
2. **规则层（大厂单向原理）**：每个窗口计算发往目标的整体入向指标——
   源端口信息熵（随机端口 = 扫描/洪泛）与纯 SYN 占比（零载荷纯 SYN / 入向 TCP 包），
   零载荷纯 SYN 流数超阈值且占比或熵异常时直接告警。

检测即处置
----------
确认攻击后通过 ``on_confirm_attack(src_ip, engine)`` 回调把 IP 交给 AutoMitigator，
由它落成系统防火墙丢弃规则。回调异常不影响检测主流程。

用法
----
    python src/live_sniffer.py --list-ifaces
    python src/live_sniffer.py --mock
    python src/live_sniffer.py --live --iface "<网卡>" --target 192.168.70.1
"""

from __future__ import annotations

import argparse
import math
import platform
import socket
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_cleaner import FEATURES  # noqa: E402
from xai_translator import DEFAULT_THRESHOLD, DDoSExplainer  # noqa: E402

try:
    from scapy.all import ICMP, IP, TCP, UDP, AsyncSniffer, get_if_addr, get_if_list
except Exception as _scapy_exc:  # pragma: no cover
    ICMP = IP = TCP = UDP = None  # type: ignore[assignment]
    AsyncSniffer = None  # type: ignore[assignment]
    get_if_addr = get_if_list = None  # type: ignore[assignment]
    _SCAPY_IMPORT_ERROR: Optional[Exception] = _scapy_exc
else:
    _SCAPY_IMPORT_ERROR = None

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
PROTO_ICMP = 1
PROTO_TCP = 6
PROTO_UDP = 17
PROTO_NAME: Dict[int, str] = {PROTO_ICMP: "ICMP", PROTO_TCP: "TCP", PROTO_UDP: "UDP"}

MIN_DURATION_US = 1.0
DEFAULT_WINDOW_SEC = 3.0
DEFAULT_THRESHOLD_VALUE = 0.95
DEFAULT_MAX_SHAP = 5
DEFAULT_RULE_MIN_FLOWS = 40
DEFAULT_SYN_RATIO = 0.5
DEFAULT_ENTROPY_THRESHOLD = 8.0
DEFAULT_CONSECUTIVE_WINDOWS = 2
DEFAULT_ATTACK_RATIO = 0.20
DEFAULT_MAX_FLOWS = 200_000
DEFAULT_MIN_PACKETS_FOR_MODEL = 3


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _is_multicast(dst_ip: str) -> bool:
    """目的地址是否组播（224.0.0.0/4）。组播探测天然无回包，不该送模型。"""
    try:
        return 224 <= int(str(dst_ip).split(".", 1)[0]) <= 239
    except (ValueError, IndexError):
        return False


def _shannon_entropy(counter: Counter) -> float:
    """以 bit 为单位的香农熵。端口分布越随机，值越接近 log2(端口数)。"""
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counter.values():
        if count <= 0:
            continue
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


# --------------------------------------------------------------------------- #
# 数据模型：纯单向流
# --------------------------------------------------------------------------- #
@dataclass
class FlowRecord:
    """一条入向单向流的窗口累计状态（不维护反向状态）。"""

    key: Tuple[str, str, int, int, int]
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int
    first_ts: float
    last_ts: float
    pkts: int = 0
    payload_bytes: int = 0
    lens: List[int] = field(default_factory=list)
    syn_cnt: int = 0
    ack_cnt: int = 0
    rst_cnt: int = 0

    def add(self, payload_len: int, flag_str: str, ts: float) -> None:
        self.pkts += 1
        self.payload_bytes += payload_len
        self.lens.append(payload_len)
        if flag_str:
            if "S" in flag_str:
                self.syn_cnt += 1
            if "A" in flag_str:
                self.ack_cnt += 1
            if "R" in flag_str:
                self.rst_cnt += 1
        if ts < self.first_ts:
            self.first_ts = ts
        if ts > self.last_ts:
            self.last_ts = ts

    def to_snapshot(self) -> "FlowSnapshot":
        raw_duration_s = max(self.last_ts - self.first_ts, 0.0)
        duration_us = max(raw_duration_s * 1e6, MIN_DURATION_US)

        if raw_duration_s > 0:
            fwd_pkts_s = self.pkts / raw_duration_s
            fwd_byts_s = self.payload_bytes / raw_duration_s
        else:
            # 单包流：时长兜底只为不除零，速率本身无意义，给 0
            fwd_pkts_s = 0.0
            fwd_byts_s = 0.0

        len_mean = self.payload_bytes / self.pkts if self.pkts else 0.0
        len_max = float(max(self.lens)) if self.lens else 0.0
        len_std = float(np.std(self.lens)) if len(self.lens) > 1 else 0.0

        features: Dict[str, float] = {
            "flow_duration": float(duration_us),
            "tot_fwd_pkts": float(self.pkts),
            "totlen_fwd_pkts": float(self.payload_bytes),
            "fwd_pkt_len_max": len_max,
            "fwd_pkt_len_mean": float(len_mean),
            "fwd_pkt_len_std": len_std,
            "fwd_pkts_s": float(fwd_pkts_s),
            "fwd_byts_s": float(fwd_byts_s),
            "syn_flag_cnt": float(self.syn_cnt),
            "ack_flag_cnt": float(self.ack_cnt),
            "rst_flag_cnt": float(self.rst_cnt),
            "protocol": float(self.proto),
        }

        meta: Dict[str, Any] = {
            "src_ip": self.src_ip,
            "dst_ip": self.dst_ip,
            "src_port": self.src_port,
            "dst_port": self.dst_port,
            "protocol": self.proto,
            "protocol_name": PROTO_NAME.get(self.proto, "OTHER"),
            "pkt_count": self.pkts,
            "payload_bytes": self.payload_bytes,
            "flow_key": self.key,
            "has_payload": self.payload_bytes > 0,
        }
        return FlowSnapshot(features=features, meta=meta)


@dataclass
class FlowSnapshot:
    features: Dict[str, float]
    meta: Dict[str, Any]

    @property
    def vector(self) -> List[float]:
        return [self.features[name] for name in FEATURES]


# --------------------------------------------------------------------------- #
# 报文解析
# --------------------------------------------------------------------------- #
def parse_packet(pkt, target_ip: Optional[str] = None):
    """解析单个报文 -> (src_ip, dst_ip, sport, dport, proto, payload_len, flags, ts)。

    非 IP / 非 TCP/UDP/ICMP / 不是发往 target 的报文返回 None。
    """
    if IP is None or not pkt.haslayer(IP):
        return None

    ip_layer = pkt[IP]
    src_ip = str(ip_layer.src)
    dst_ip = str(ip_layer.dst)
    if target_ip and dst_ip != target_ip:
        return None

    proto = int(ip_layer.proto)
    ts = float(getattr(pkt, "time", time.time()))

    # 用 IP 头里的总长度反推 payload，不能用 len(bytes(l4.payload))：
    # 以太网最小帧 60 字节，SYN 只有 54 字节，网卡会补 6 字节 padding，
    # scapy 会把 padding 当成 TCP 载荷，导致"零载荷 SYN"被误判成有载荷。
    ip_hdr_len = int(ip_layer.ihl or 5) * 4
    ip_total_len = int(ip_layer.len) if ip_layer.len else len(bytes(ip_layer))

    flag_str = ""
    payload_len = 0

    if TCP is not None and pkt.haslayer(TCP):
        l4 = pkt[TCP]
        sport, dport = int(l4.sport), int(l4.dport)
        proto = PROTO_TCP
        flag_str = str(l4.flags)
        tcp_hdr_len = int(l4.dataofs or 5) * 4
        payload_len = max(0, ip_total_len - ip_hdr_len - tcp_hdr_len)
    elif UDP is not None and pkt.haslayer(UDP):
        l4 = pkt[UDP]
        sport, dport = int(l4.sport), int(l4.dport)
        proto = PROTO_UDP
        udp_len = int(l4.len) if l4.len else 0
        payload_len = max(0, udp_len - 8) if udp_len else max(0, ip_total_len - ip_hdr_len - 8)
    elif ICMP is not None and pkt.haslayer(ICMP):
        sport, dport = 0, 0
        proto = PROTO_ICMP
        payload_len = max(0, ip_total_len - ip_hdr_len - 8)
    else:
        return None

    return src_ip, dst_ip, sport, dport, proto, payload_len, flag_str, ts


def flow_key(src_ip: str, dst_ip: str, sport: int, dport: int, proto: int) -> Tuple[str, str, int, int, int]:
    """纯单向五元组：方向固定为 src -> dst，不做 min/max 归一。"""
    return (src_ip, dst_ip, sport, dport, proto)


# --------------------------------------------------------------------------- #
# 聚合器：单向流 + 窗口级统计
# --------------------------------------------------------------------------- #
class FlowAggregator:
    """线程安全的单向下行聚合器：抓包线程写入，窗口线程快照并清空。"""

    def __init__(self, window_sec: float = DEFAULT_WINDOW_SEC, max_flows: int = DEFAULT_MAX_FLOWS,
                 target_ip: Optional[str] = None) -> None:
        self.window_sec = float(window_sec)
        self.max_flows = int(max_flows)
        self.target_ip = target_ip

        self._flows: Dict[Tuple[str, str, int, int, int], FlowRecord] = {}
        self._lock = threading.Lock()
        self._pkt_total = 0
        self._byte_total = 0
        self._proto_pkts: Dict[int, int] = defaultdict(int)
        self._tcp_pkts = 0
        self._zero_syn_pkts = 0
        self._src_port_counter: Counter = Counter()
        self._dropped_flows = 0

    def add_packet(self, pkt) -> bool:
        parsed = parse_packet(pkt, self.target_ip)
        if parsed is None:
            return False

        src_ip, dst_ip, sport, dport, proto, payload_len, flag_str, ts = parsed
        is_zero_syn = proto == PROTO_TCP and payload_len == 0 and "S" in flag_str and "A" not in flag_str
        key = flow_key(src_ip, dst_ip, sport, dport, proto)

        with self._lock:
            self._pkt_total += 1
            self._byte_total += len(bytes(pkt))
            self._proto_pkts[proto] += 1

            if proto == PROTO_TCP:
                self._tcp_pkts += 1
                self._src_port_counter[sport] += 1
                if is_zero_syn:
                    self._zero_syn_pkts += 1

            flow = self._flows.get(key)
            if flow is None:
                if len(self._flows) >= self.max_flows:
                    self._dropped_flows += 1
                    return False
                flow = FlowRecord(
                    key=key, src_ip=src_ip, dst_ip=dst_ip,
                    src_port=sport, dst_port=dport, proto=proto,
                    first_ts=ts, last_ts=ts,
                )
                self._flows[key] = flow
            flow.add(payload_len, flag_str, ts)
            return True

    def snapshot_and_reset(self) -> Tuple[List[FlowSnapshot], Dict[str, Any]]:
        with self._lock:
            records = list(self._flows.values())
            meta = {
                "total_packets": self._pkt_total,
                "total_bytes": self._byte_total,
                "proto_pkt_counts": dict(self._proto_pkts),
                "tcp_pkts": self._tcp_pkts,
                "zero_syn_pkts": self._zero_syn_pkts,
                "src_port_counter": Counter(self._src_port_counter),
                "dropped_flows": self._dropped_flows,
            }
            self._flows.clear()
            self._pkt_total = 0
            self._byte_total = 0
            self._proto_pkts = defaultdict(int)
            self._tcp_pkts = 0
            self._zero_syn_pkts = 0
            self._src_port_counter = Counter()
            self._dropped_flows = 0

        return [record.to_snapshot() for record in records], meta

    @property
    def active_flows(self) -> int:
        with self._lock:
            return len(self._flows)


# --------------------------------------------------------------------------- #
# 网卡工具
# --------------------------------------------------------------------------- #
def _collect_local_ips() -> Set[str]:
    ips: Set[str] = {"127.0.0.1"}
    if get_if_list is not None and get_if_addr is not None:
        try:
            for name in get_if_list():
                try:
                    addr = str(get_if_addr(name))
                except Exception:
                    continue
                if addr and addr != "0.0.0.0":
                    ips.add(addr)
        except Exception:
            pass
    for probe in ("223.5.5.5", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.settimeout(0.3)
                sock.connect((probe, 80))
                ips.add(sock.getsockname()[0])
                break
        except Exception:
            continue
    return {ip for ip in ips if ip and not ip.startswith("0.")}


def list_interfaces() -> List[Dict[str, str]]:
    if get_if_list is None:
        raise RuntimeError(
            "scapy 未正确加载，无法枚举网卡。请先 `pip install scapy`，"
            "Windows 还需安装 Npcap。"
        )
    interfaces: List[Dict[str, str]] = []
    try:
        names = list(get_if_list())
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"枚举网卡失败（Windows 通常是没有安装 Npcap）: {exc}") from exc
    for name in names:
        try:
            addr = str(get_if_addr(name))
        except Exception:
            addr = ""
        interfaces.append({"name": name, "ip": addr})
    return interfaces


def print_interfaces() -> None:
    print("=" * 88)
    print("本机可用网卡")
    print("=" * 88)
    try:
        items = list_interfaces()
    except Exception as exc:
        print(f"[错误] {exc}")
        return
    if not items:
        print("(未发现网卡；Windows 请确认已安装 Npcap 并勾选 WinPcap API-compatible Mode)")
        return
    for idx, item in enumerate(items, 1):
        print(f"  {idx:2d}. {item['name']:<52s} {item['ip'] or '-'}")
    print("\n用法: python src/live_sniffer.py --live --iface \"<上面的 name>\" [--target <靶机IP>]")


# --------------------------------------------------------------------------- #
# 检测引擎
# --------------------------------------------------------------------------- #
class LiveDDoSSniffer:
    """纯单向入向抓包 + 12 维检测 + 窗口级规则 + 自动阻断联动。"""

    def __init__(
        self,
        iface: Optional[str] = None,
        window_sec: float = DEFAULT_WINDOW_SEC,
        threshold: float = DEFAULT_THRESHOLD_VALUE,
        explainer: Optional[DDoSExplainer] = None,
        on_window_processed: Optional[Callable[[Dict[str, Any], List[Dict[str, Any]]], None]] = None,
        max_shap_per_window: int = DEFAULT_MAX_SHAP,
        rule_min_zero_payload_flows: int = DEFAULT_RULE_MIN_FLOWS,
        rule_syn_ratio: float = DEFAULT_SYN_RATIO,
        rule_entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
        consecutive_windows: int = DEFAULT_CONSECUTIVE_WINDOWS,
        attack_ratio_threshold: float = DEFAULT_ATTACK_RATIO,
        bpf_filter: str = "ip",
        max_flows: int = DEFAULT_MAX_FLOWS,
        target_ip: Optional[str] = None,
        min_packets_for_model: int = DEFAULT_MIN_PACKETS_FOR_MODEL,
        model_skip_zero_payload: bool = True,
        streak_min_hits: int = 3,
        on_confirm_attack: Optional[Callable[[str, str, str], None]] = None,
        include_local_src: bool = False,
    ) -> None:
        self.iface = iface
        self.window_sec = float(window_sec)
        self.threshold = float(threshold)
        self.target_ip = (target_ip or "").strip() or None
        self.on_window_processed = on_window_processed
        self.on_confirm_attack = on_confirm_attack

        self.max_shap_per_window = int(max_shap_per_window)
        self.rule_min_zero_payload_flows = int(rule_min_zero_payload_flows)
        self.rule_syn_ratio = float(rule_syn_ratio)
        self.rule_entropy_threshold = float(rule_entropy_threshold)
        self.consecutive_windows = max(1, int(consecutive_windows))
        self.attack_ratio_threshold = float(attack_ratio_threshold)
        self.max_flows = int(max_flows)
        self.bpf_filter = bpf_filter
        self.min_packets_for_model = max(1, int(min_packets_for_model))
        self.model_skip_zero_payload = bool(model_skip_zero_payload)
        self.streak_min_hits = max(1, int(streak_min_hits))
        # 默认把本机自身发起的流排除在规则统计之外（本机连不上外网是常态）
        self.include_local_src = bool(include_local_src)

        self._explainer = explainer or DDoSExplainer(threshold=self.threshold)
        self._aggregator = FlowAggregator(
            window_sec=self.window_sec, max_flows=self.max_flows, target_ip=self.target_ip
        )
        self._active_keys: Dict[Tuple[str, str, int, int, int], int] = {}
        self.active_key_ttl = 3
        self._pending_zero_keys: Dict[Tuple[str, str, int, int, int], Tuple[int, str, str, float, float, int]] = {}
        self.zero_key_ttl = 6
        self.zero_confirm_windows = 2
        self._ip_streak: Dict[str, int] = {}
        self._window_seq = 0
        self.local_ips: Set[str] = _collect_local_ips()

        self._sniffer: Optional[Any] = None
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self.total_windows = 0
        self.total_alerts = 0
        self.total_packets = 0
        self.total_flows = 0
        self.blocked_ips: Set[str] = set()
        self.started_at: Optional[str] = None

    # ------------------------------------------------------------------ #
    def _bpf(self) -> str:
        if self.target_ip:
            return f"ip and dst host {self.target_ip}"
        return self.bpf_filter

    def start(self) -> None:
        if self._sniffer is not None and getattr(self._sniffer, "running", False):
            raise RuntimeError("抓包已在运行中")
        if AsyncSniffer is None:
            raise RuntimeError(
                "scapy 未正确加载，无法抓包。请 `pip install scapy`；"
                "Windows 还需安装 Npcap 并以管理员身份运行。"
            )

        self._stop_event.clear()
        self._sniffer = AsyncSniffer(
            iface=self.iface,
            filter=self._bpf(),
            prn=self._handle_packet,
            store=False,
        )
        self._sniffer.start()
        time.sleep(0.4)
        if not getattr(self._sniffer, "running", False):
            raise RuntimeError(
                "抓包线程未能启动：通常是权限不足或未安装 Npcap。\n"
                "Windows: 安装 Npcap(勾选 WinPcap API-compatible Mode) 并以管理员身份运行终端；\n"
                "Linux: 使用 root 或 `sudo setcap cap_net_raw,cap_net_admin+eip $(which python3)`。"
            )

        self.started_at = _now_iso()
        self._worker = threading.Thread(target=self._window_loop, name="ddos-window-worker", daemon=True)
        self._worker.start()

    def stop(self, timeout: float = 5.0, flush: bool = True) -> None:
        self._stop_event.set()
        if self._sniffer is not None:
            try:
                self._sniffer.stop()
            except Exception:
                pass
            self._sniffer = None
        if self._worker is not None:
            self._worker.join(timeout=timeout)
            self._worker = None
        if flush and self._aggregator.active_flows > 0:
            try:
                self.process_window()
            except Exception as exc:
                print(f"[警告] 处理残余窗口失败: {exc}")

    def _window_loop(self) -> None:
        while not self._stop_event.wait(self.window_sec):
            try:
                self.process_window()
            except Exception:
                print("[错误] 窗口处理异常，已跳过本窗口:")
                traceback.print_exc()

    def _handle_packet(self, pkt) -> None:
        try:
            self._aggregator.add_packet(pkt)
        except Exception:
            pass

    def set_threshold(self, value: float) -> None:
        value = float(value)
        if not 0.0 < value < 1.0:
            raise ValueError(f"阈值必须在 (0, 1) 区间内，收到 {value}")
        self.threshold = value
        self._explainer.threshold = value

    # ------------------------------------------------------------------ #
    def process_window(self) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        started = time.perf_counter()
        snapshots, window_meta = self._aggregator.snapshot_and_reset()
        self._window_seq += 1
        seq = self._window_seq

        tcp_pkts = int(window_meta.get("tcp_pkts", 0))
        zero_syn_pkts = int(window_meta.get("zero_syn_pkts", 0))
        syn_ratio = zero_syn_pkts / tcp_pkts if tcp_pkts else 0.0
        src_port_counter: Counter = window_meta.get("src_port_counter") or Counter()
        entropy = _shannon_entropy(src_port_counter)

        alerts: List[Dict[str, Any]] = []

        # ---------- 准入过滤 ----------
        candidates: List[FlowSnapshot] = []
        skipped_short = skipped_zero = skipped_multicast = 0
        for snap in snapshots:
            dst_ip = str(snap.meta["dst_ip"])
            if _is_multicast(dst_ip):
                skipped_multicast += 1
                continue
            if self.model_skip_zero_payload and snap.features["totlen_fwd_pkts"] == 0.0:
                skipped_zero += 1
                continue
            if snap.meta["pkt_count"] < self.min_packets_for_model:
                skipped_short += 1
                continue
            candidates.append(snap)

        # ---------- 引擎 1：模型批量初筛 ----------
        attack_pairs: List[Tuple[FlowSnapshot, float]] = []
        if candidates:
            matrix = np.asarray([s.vector for s in candidates], dtype=np.float64)
            probs = self._explainer.model.predict_proba(matrix)[:, 1]
            for snap, prob in zip(candidates, probs):
                if float(prob) >= self.threshold:
                    attack_pairs.append((snap, float(prob)))

        total_flows = len(snapshots)
        evaluated = len(candidates)
        attack_flows = len(attack_pairs)
        attack_ratio = attack_flows / evaluated if evaluated else 0.0

        # ---------- 连续窗口确认 ----------
        ip_hits: Dict[str, int] = defaultdict(int)
        for snap, _ in attack_pairs:
            ip_hits[f"src:{snap.meta['src_ip']}"] += 1
            ip_hits[f"dst:{snap.meta['dst_ip']}"] += 1
        hit_keys = {k for k, c in ip_hits.items() if c >= self.streak_min_hits}
        self._update_streaks(hit_keys)

        confirmed: List[Tuple[FlowSnapshot, float]] = []
        for snap, prob in attack_pairs:
            src_streak = self._ip_streak.get(f"src:{snap.meta['src_ip']}", 0)
            if src_streak >= self.consecutive_windows or attack_ratio > self.attack_ratio_threshold:
                confirmed.append((snap, prob))
        confirmed.sort(key=lambda item: item[1], reverse=True)

        # ---------- SHAP 限流 ----------
        explained = confirmed[: self.max_shap_per_window]
        for snap, _prob in explained:
            try:
                alert = self._explainer.explain_flow(snap.features, threshold=self.threshold)
            except Exception as exc:
                print(f"[警告] SHAP 归因失败，已降级为统计告警: {exc}")
                alert = self._fallback_alert(snap)
            alert.update({
                "src_ip": snap.meta["src_ip"],
                "dst_ip": snap.meta["dst_ip"],
                "src_port": snap.meta["src_port"],
                "dst_port": snap.meta["dst_port"],
                "protocol": snap.meta["protocol"],
                "protocol_name": snap.meta["protocol_name"],
                "engine": "lightgbm",
            })
            alerts.append(alert)
            if self.on_confirm_attack:
                try:
                    self.on_confirm_attack(str(snap.meta["src_ip"]), "lightgbm", str(alert.get("alert_id", "")))
                except Exception:
                    pass
                self.blocked_ips.add(str(snap.meta["src_ip"]))

        # ---------- 引擎 2：规则兜底（零载荷纯 SYN 频次 + 熵/占比） ----------
        rule_alerts, zero_count = self._rule_engine(
            snapshots, seq, syn_ratio, entropy, tcp_pkts
        )
        alerts.extend(rule_alerts)

        protocol_dist: Dict[str, int] = {"TCP": 0, "UDP": 0, "ICMP": 0, "OTHER": 0}
        for snap in snapshots:
            name = PROTO_NAME.get(int(snap.meta["protocol"]), "OTHER")
            protocol_dist[name] = protocol_dist.get(name, 0) + 1

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        stats: Dict[str, Any] = {
            "timestamp": _now_iso(),
            "window_seq": seq,
            "window_sec": self.window_sec,
            "target_ip": self.target_ip,
            "total_packets": int(window_meta["total_packets"]),
            "total_bytes": int(window_meta["total_bytes"]),
            "tcp_pkts": tcp_pkts,
            "total_flows": total_flows,
            "evaluated_flows": evaluated,
            "skipped_short_flows": skipped_short,
            "skipped_zero_payload_flows": skipped_zero,
            "skipped_multicast_flows": skipped_multicast,
            "normal_flows": evaluated - attack_flows,
            "attack_flows": attack_flows,
            "confirmed_flows": len(confirmed),
            "explained_flows": len(explained),
            "suppressed_flows": len(confirmed) - len(explained),
            "attack_ratio": round(attack_ratio, 4),
            "src_port_entropy": round(entropy, 3),
            "syn_ratio": round(syn_ratio, 4),
            "zero_syn_flows": zero_count,
            "blocked_ips_count": len(self.blocked_ips),
            "protocol_dist": protocol_dist,
            "threshold": self.threshold,
            "processing_ms": round(elapsed_ms, 2),
            "dropped_flows": int(window_meta["dropped_flows"]),
            "rule_alerts": len(rule_alerts),
        }

        self.total_windows += 1
        self.total_alerts += len(alerts)
        self.total_packets += int(window_meta["total_packets"])
        self.total_flows += total_flows

        if self.on_window_processed is not None:
            try:
                self.on_window_processed(stats, alerts)
            except Exception as exc:
                print(f"[警告] on_window_processed 回调异常: {exc}")

        return stats, alerts

    # ------------------------------------------------------------------ #
    def _update_streaks(self, hit_keys: Set[str]) -> None:
        updated: Dict[str, int] = {}
        for key, streak in self._ip_streak.items():
            if key in hit_keys:
                updated[key] = streak + 1
        for key in hit_keys:
            if key not in updated:
                updated[key] = 1
        self._ip_streak = updated

    def _rule_engine(
        self,
        snapshots: List[FlowSnapshot],
        seq: int,
        syn_ratio: float,
        entropy: float,
        tcp_pkts: int,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """零载荷纯 SYN 频次 + 纯 SYN 占比/源端口熵。"""
        # 1) 收集本窗口的零载荷纯 SYN 流，挂起等待确认
        for snap in snapshots:
            key = snap.meta.get("flow_key")
            if key is None or int(snap.meta["protocol"]) != PROTO_TCP:
                continue
            f = snap.features
            if (
                f["totlen_fwd_pkts"] == 0.0
                and f["syn_flag_cnt"] >= 1
                and f["ack_flag_cnt"] == 0
            ):
                self._pending_zero_keys.setdefault(
                    key,
                    (seq, str(snap.meta["src_ip"]), str(snap.meta["dst_ip"]),
                     syn_ratio, entropy, tcp_pkts),
                )

        for key, (first_seq, _s, _d, _r, _e, _t) in list(self._pending_zero_keys.items()):
            if seq - first_seq > self.zero_key_ttl:
                self._pending_zero_keys.pop(key, None)

        # 指标取"挂起那一批"的窗口值：确认往往发生在后面的空窗口，那时
        # syn_ratio/entropy 已经被清零，不能拿确认时刻的值去判定。
        confirmed_zero: List[Tuple[str, str, float, float, int]] = []
        for key, item in list(self._pending_zero_keys.items()):
            first_seq, src_ip, dst_ip, ratio_at, entropy_at, tcp_at = item
            if seq - first_seq >= self.zero_confirm_windows:
                confirmed_zero.append((src_ip, dst_ip, ratio_at, entropy_at, tcp_at))
                self._pending_zero_keys.pop(key, None)

        zero_count = len(confirmed_zero)
        if zero_count < self.rule_min_zero_payload_flows:
            return [], zero_count

        max_ratio = max(r for _, _, r, _, _ in confirmed_zero)
        max_entropy = max(e for _, _, _, e, _ in confirmed_zero)

        # 2) 触发条件：频次够 + 占比或熵至少一项异常
        if max_ratio < self.rule_syn_ratio and max_entropy < self.rule_entropy_threshold:
            return [], zero_count

        by_src: Counter = Counter(ip for ip, _, _, _, _ in confirmed_zero)
        alerts: List[Dict[str, Any]] = []
        for ip, count in by_src.most_common(3):
            if not self.include_local_src and ip in self.local_ips:
                continue
            stats = {
                "src_ip": ip,
                "target_ip": self.target_ip or "-",
                "window_sec": self.window_sec,
                "zero_payload_tcp_flows": count,
                "flow_threshold": self.rule_min_zero_payload_flows,
                "tcp_pkts": max(t for _, _, _, _, t in confirmed_zero),
                "syn_ratio": round(max_ratio, 3),
                "src_port_entropy": round(max_entropy, 3),
                "matched_by": "源 IP",
            }
            try:
                alert = self._explainer.explain_rule_alert("syn_flood_zero_payload", stats)
            except Exception as exc:
                print(f"[警告] 规则告警生成失败: {exc}")
                continue
            alert.update({"src_ip": ip, "dst_ip": self.target_ip or "-", "engine": "rule"})
            alerts.append(alert)
            if self.on_confirm_attack:
                try:
                    self.on_confirm_attack(ip, "rule", str(alert.get("alert_id", "")))
                except Exception:
                    pass
                self.blocked_ips.add(ip)

        return alerts, zero_count

    def _fallback_alert(self, snap: FlowSnapshot) -> Dict[str, Any]:
        prob = float(self._explainer.model.predict_proba(np.asarray([snap.vector]))[0, 1])
        return {
            "alert_id": f"ALT-{datetime.now().strftime('%Y%m%d%H%M%S')}-fb",
            "timestamp": _now_iso(),
            "source": "model",
            "is_attack": True,
            "probability": round(prob, 8),
            "threshold": self.threshold,
            "severity": "high" if prob >= 0.99 else "medium",
            "summary": "模型判定为攻击，但 SHAP 归因计算失败，已降级为统计告警。",
            "shap_chart_data": [],
            "human_readable_reasons": ["本次未能生成特征归因，请检查 shap 运行环境。"],
            "disposal_advice": ["人工复核该流的原始报文，并检查 SHAP 解释器是否正常加载。"],
            "explain_math": {},
        }


# --------------------------------------------------------------------------- #
# 单元测试：mock
# --------------------------------------------------------------------------- #
def _tcp_pkt(src, dst, sport, dport, flags, payload, ts):
    pkt = IP(src=src, dst=dst) / TCP(sport=sport, dport=dport, flags=flags)
    if payload:
        pkt = pkt / payload
    pkt.time = ts
    return pkt


def _udp_pkt(src, dst, sport, dport, payload, ts):
    pkt = IP(src=src, dst=dst) / UDP(sport=sport, dport=dport)
    if payload:
        pkt = pkt / payload
    pkt.time = ts
    return pkt


def verify_feature_math() -> None:
    print("=" * 88)
    print("单元测试 1：12 维单向特征计算")
    print("=" * 88)

    agg = FlowAggregator(target_ip="10.0.0.2")
    base = 1_000_000.0
    # 入向三个包：100B、200B、300B，跨度 0.1 s
    agg.add_packet(_tcp_pkt("10.0.0.1", "10.0.0.2", 1111, 80, "PA", b"a" * 100, base))
    agg.add_packet(_tcp_pkt("10.0.0.1", "10.0.0.2", 1111, 80, "PA", b"a" * 200, base + 0.05))
    agg.add_packet(_tcp_pkt("10.0.0.1", "10.0.0.2", 1111, 80, "PA", b"a" * 300, base + 0.10))
    # 反向包应当被忽略（纯单向）
    agg.add_packet(_tcp_pkt("10.0.0.2", "10.0.0.1", 80, 1111, "PA", b"b" * 999, base + 0.06))

    snaps, meta = agg.snapshot_and_reset()
    assert len(snaps) == 1, "只应聚合出 1 条单向流"
    f = snaps[0].features
    checks = [
        ("flow_duration", f["flow_duration"], 100_000.0, 1e-6),
        ("tot_fwd_pkts", f["tot_fwd_pkts"], 3.0, 1e-9),
        ("totlen_fwd_pkts", f["totlen_fwd_pkts"], 600.0, 1e-9),
        ("fwd_pkt_len_max", f["fwd_pkt_len_max"], 300.0, 1e-9),
        ("fwd_pkt_len_mean", f["fwd_pkt_len_mean"], 200.0, 1e-9),
        ("fwd_pkt_len_std", f["fwd_pkt_len_std"], float(np.std([100, 200, 300])), 1e-6),
        ("fwd_pkts_s", f["fwd_pkts_s"], 30.0, 1e-6),
        ("fwd_byts_s", f["fwd_byts_s"], 6000.0, 1e-6),
        ("syn_flag_cnt", f["syn_flag_cnt"], 0.0, 1e-9),
        ("ack_flag_cnt", f["ack_flag_cnt"], 3.0, 1e-9),
        ("rst_flag_cnt", f["rst_flag_cnt"], 0.0, 1e-9),
        ("protocol", f["protocol"], 6.0, 1e-9),
    ]
    for name, actual, expected, tol in checks:
        ok = abs(actual - expected) <= max(abs(expected) * 1e-9, tol)
        print(f"  {name:<18s} 实际={actual:>14.4f}  期望={expected:>14.4f}  {'OK' if ok else 'FAIL'}")
        assert ok, f"特征 {name} 计算错误: {actual} != {expected}"
    print(f"  窗口统计: tcp_pkts={meta['tcp_pkts']} zero_syn={meta['zero_syn_pkts']}")

    # 单包流
    agg2 = FlowAggregator()
    agg2.add_packet(_udp_pkt("10.0.0.9", "10.0.0.10", 5353, 53, b"x" * 500, base))
    snap2, _ = agg2.snapshot_and_reset()
    single = snap2[0].features
    assert single["flow_duration"] == 1.0, "单包流 duration 应兜底 1.0 µs"
    assert single["fwd_pkts_s"] == 0.0 and single["fwd_byts_s"] == 0.0, "单包流速率应为 0"
    print("  单包流: flow_duration=1.0 µs, 速率=0  OK")
    print("[通过] 12 维计算与单包流兜底逻辑正确\n")


def _inject_normal(sniffer, base_ts, count, prefix, dst):
    for i in range(count):
        sport = 40000 + i
        src = f"{prefix}.{i + 1}"
        for j in range(4):
            sniffer._handle_packet(_tcp_pkt(src, dst, sport, 443, "PA", b"q" * 300, base_ts + i * 0.01 + j * 0.005))


def _inject_udp_flood(sniffer, base_ts, src, dst, flows=6, pkts=12):
    for i in range(flows):
        sport = 50000 + i
        for j in range(pkts):
            sniffer._handle_packet(_udp_pkt(src, dst, sport, 53, b"x" * 1000, base_ts + j * 0.001))


def _inject_zero_syn(sniffer, base_ts, src, dst, count=50):
    for i in range(count):
        sniffer._handle_packet(_tcp_pkt(src, dst, 30000 + i, 80, "S", b"", base_ts + i * 0.0005))


def run_mock_test(threshold: float, window_sec: float, rule_threshold: int, target_ip: Optional[str]) -> int:
    if IP is None:
        print("[错误] scapy 未安装，mock 模式同样需要 scapy 构造报文：pip install scapy")
        return 2

    verify_feature_math()

    print("=" * 88)
    print("单元测试 2：纯单向双引擎全链路（mock 注入）")
    print("=" * 88)

    captured: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    blocked: List[Tuple[str, str]] = []

    def on_window(stats, alerts):
        captured.append((stats, alerts))

    def on_confirm(ip, engine, alert_id):
        blocked.append((ip, engine))

    target = target_ip or "203.0.113.10"
    sniffer = LiveDDoSSniffer(
        window_sec=window_sec,
        threshold=threshold,
        on_window_processed=on_window,
        on_confirm_attack=on_confirm,
        rule_min_zero_payload_flows=rule_threshold,
        target_ip=target,
    )
    print(f"阈值={threshold} | 窗口={window_sec}s | 目标={target} | "
          f"SHAP 限流={sniffer.max_shap_per_window} | 规则阈值={rule_threshold}")

    base = time.time()
    n_normal = 40

    print("\n" + "-" * 88)
    print(f"窗口 1：{n_normal} 条正常入向会话 + 6 条 UDP 洪泛流（首轮命中，应被连续窗口机制拦截）")
    print("-" * 88)
    _inject_normal(sniffer, base, n_normal, "192.168.1", target)
    _inject_udp_flood(sniffer, base, "198.51.100.77", target)
    stats1, alerts1 = sniffer.process_window()
    _print_window(stats1, alerts1)

    print("\n" + "-" * 88)
    print("窗口 2：攻击持续（连续第 2 窗口） + 60 条零载荷纯 SYN（应触发规则）")
    print("-" * 88)
    _inject_normal(sniffer, base + window_sec, n_normal, "192.168.1", target)
    _inject_udp_flood(sniffer, base + window_sec, "198.51.100.77", target)
    _inject_zero_syn(sniffer, base + window_sec, "203.0.113.66", target, 200)
    stats2, alerts2 = sniffer.process_window()
    _print_window(stats2, alerts2)

    alerts_confirm: List[Dict[str, Any]] = []
    for seq in (3, 4):
        print("\n" + "-" * 88)
        print(f"窗口 {seq}：空窗口 —— 零载荷流挂起满 2 个窗口后确认")
        print("-" * 88)
        stats_x, alerts_x = sniffer.process_window()
        _print_window(stats_x, alerts_x)
        if alerts_x:
            alerts_confirm = alerts_x

    print("=" * 88)
    print("断言")
    print("=" * 88)
    model1 = [a for a in alerts1 if a.get("engine") == "lightgbm"]
    assert not model1, "首轮不应直接确认告警（连续窗口机制）"
    print("  [OK] 窗口 1：超阈值存在但未确认（连续窗口机制生效）")

    model2 = [a for a in alerts2 if a.get("engine") == "lightgbm"]
    assert model2, "第 2 窗口应确认模型告警"
    print(f"  [OK] 窗口 2：确认 {len(model2)} 条模型告警（限流 {sniffer.max_shap_per_window} 条）")

    rule_alerts = [a for a in alerts_confirm if a.get("engine") == "rule"]
    assert rule_alerts, "零载荷纯 SYN 应在挂起 2 窗口后触发规则兜底"
    st = rule_alerts[0].get("rule_stats", {})
    print(f"  [OK] 规则兜底：{st.get('zero_payload_tcp_flows')} 条 / "
          f"syn_ratio={st.get('syn_ratio')} / 熵={st.get('src_port_entropy')}")

    assert blocked, "确认攻击后应回调 on_confirm_attack 触发阻断"
    print(f"  [OK] 阻断回调命中 {len(blocked)} 次：{sorted(set(ip for ip, _ in blocked))}")

    assert stats2["src_port_entropy"] > 0 and stats2["syn_ratio"] > 0
    print(f"  [OK] 窗口级统计: 熵={stats2['src_port_entropy']} bit, "
          f"纯 SYN 占比={stats2['syn_ratio']}, 拦截数={stats2['blocked_ips_count']}")

    print("\n[通过] 纯单向 12 维 + 双引擎 + 阻断联动 全链路跑通\n")
    return 0


def _print_window(stats, alerts):
    print(f"  序号={stats['window_seq']}  包数={stats['total_packets']}  总流数={stats['total_flows']}"
          f"  送模型={stats['evaluated_flows']}  跳过零载荷={stats['skipped_zero_payload_flows']}"
          f"  跳过短流={stats['skipped_short_flows']}")
    print(f"  正常={stats['normal_flows']}  超阈值={stats['attack_flows']}  确认={stats['confirmed_flows']}"
          f"  解释={stats['explained_flows']}  抑制={stats['suppressed_flows']}")
    print(f"  熵={stats['src_port_entropy']} bit  纯SYN占比={stats['syn_ratio']:.3f}"
          f"  TCP包={stats['tcp_pkts']}  拦截IP={stats['blocked_ips_count']}"
          f"  耗时={stats['processing_ms']} ms")
    if not alerts:
        print("  告警: (无)")
        return
    print(f"  告警: {len(alerts)} 条")
    for a in alerts[:3]:
        print(f"    - [{a.get('engine')}] {a.get('summary', '')[:70]}")
        print(f"      {a.get('src_ip')} -> {a.get('dst_ip')}  (prob={a.get('probability')})")


# --------------------------------------------------------------------------- #
# live 模式
# --------------------------------------------------------------------------- #
def run_live(iface, duration, threshold, window_sec, rule_threshold, target_ip) -> int:
    print("=" * 88)
    print("实时抓包模式（纯单向入向）")
    print("=" * 88)
    print(f"网卡={iface or '(默认)'}  目标={target_ip or '(不过滤)'}  时长={duration}s  "
          f"窗口={window_sec}s  阈值={threshold}  规则阈值={rule_threshold}")

    def on_window(stats, alerts):
        _print_window(stats, alerts)

    sniffer = LiveDDoSSniffer(
        iface=iface,
        window_sec=window_sec,
        threshold=threshold,
        on_window_processed=on_window,
        rule_min_zero_payload_flows=rule_threshold,
        target_ip=target_ip,
    )
    try:
        sniffer.start()
    except Exception as exc:
        print(f"\n[错误] 启动失败: {exc}")
        print("排查: Windows 装 Npcap(勾选 WinPcap API-compatible Mode) 并用管理员终端；Linux 用 root")
        return 3

    started = time.time()
    try:
        while time.time() - started < duration:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[提示] 收到中断信号")
    finally:
        sniffer.stop()

    print("=" * 88)
    print("采样结束")
    print("=" * 88)
    print(f"  窗口数={sniffer.total_windows}  累计包数={sniffer.total_packets}"
          f"  累计流数={sniffer.total_flows}  累计告警={sniffer.total_alerts}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="阶段四: 纯单向入向抓包 + 12 维检测 + 双引擎 + 阻断联动",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="真实抓包模式")
    mode.add_argument("--mock", action="store_true", help="模拟注入自检模式（无需权限）")
    parser.add_argument("--list-ifaces", action="store_true", help="列出本机网卡后退出")
    parser.add_argument("--iface", default=None, help="网卡名（默认系统默认接口）")
    parser.add_argument("--target", default=None, help="只统计发往该目标 IP 的入向包")
    parser.add_argument("--duration", type=float, default=15.0, help="live 模式采样秒数")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW_SEC, help="聚合窗口秒数")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_VALUE, help="告警阈值")
    parser.add_argument("--rule-threshold", type=int, default=DEFAULT_RULE_MIN_FLOWS,
                        help="零载荷纯 SYN 流触发规则的最小条数")
    args = parser.parse_args(argv)

    if args.list_ifaces:
        print_interfaces()
        return 0
    if args.mock:
        return run_mock_test(args.threshold, args.window, args.rule_threshold, args.target)
    if args.live:
        return run_live(args.iface, args.duration, args.threshold, args.window,
                        args.rule_threshold, args.target)

    parser.print_help()
    print("\n提示：先用 --mock 自检，再用 --live 真实抓包。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
