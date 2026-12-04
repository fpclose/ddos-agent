#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段六：端到端模拟流量生成器（正常业务 / 突发 / UDP 洪泛 / 零载荷 SYN 洪水）。

用于局域网双机（或虚拟机 + 宿主机）的闭环测试，产出毕业论文第 5 章的实测数据。
配合阶段五的大屏使用：一台机器跑 ``src/app.py`` + ``--mode server``，另一台跑攻击模式。

测试拓扑（推荐）
----------------
    攻击端 (Kali 192.168.70.135)  --流量-->  靶机/检测端 (Windows 或 Ubuntu)
                                              ├─ python src/app.py                (大屏 + 抓包)
                                              └─ python scripts/sim_traffic.py --mode server

四种测试用例与判定标准
----------------------
| 模式        | 目标引擎            | 预期结果                                                    |
|-------------|---------------------|-------------------------------------------------------------|
| normal      | LightGBM            | 绿线抬升，``attack_flows = 0``，0 误报                       |
| burst       | LightGBM（低误报核心）| 大载荷并发，仍然 0 误报（FPR = 0）                          |
| udp_flood   | LightGBM 白盒        | 第 1 窗口被连续判定拦截；第 2 窗口出蓝色【LightGBM 白盒】告警 |
| syn_flood   | 规则兜底             | 零载荷流不送模型，直接出橙色【规则兜底】告警                  |

Linux 等价命令（Kali 交叉验证用）
--------------------------------
    # 1) 正常业务（iperf3 打 TCP 吞吐）
    iperf3 -c 192.168.70.1 -p 8080 -t 15 -P 4

    # 2) 正常突发大流量
    iperf3 -c 192.168.70.1 -p 8080 -t 15 -P 16 -w 256K

    # 3) UDP 洪泛（hping3，10+ 包/流、无回包）
    sudo hping3 --udp -p 9999 --flood --data 1400 192.168.70.1

    # 4) 零载荷 SYN 洪水（hping3，随机源端口）
    sudo hping3 -S -p 8080 -i u2000 --rand-source 192.168.70.1
    # 指定源端口范围、单包即断（本项目 syn_flood 的等价写法）
    sudo hping3 -S -p 8080 --spoof 192.168.70.200 --rand-source -c 60 192.168.70.1

**syn_flood 的前置条件（重要）**：规则引擎判定的是"零载荷且无回包"的 TCP 流。
如果靶机内核给关闭端口回 RST，``tot_bwd_pkts`` 会变成 1，规则就不会命中。
测试前请在靶机执行：

    sudo iptables -I INPUT -p tcp --dport 8080 -j DROP      # Linux
    # Windows: netsh advfirewall firewall add rule name="drop-sim" dir=in action=block protocol=TCP localport=8080

或者在靶机上关闭该端口的服务、且用不存在的主机做目标。

用法
----
    # 靶机（Windows / Ubuntu）起回显服务
    python scripts/sim_traffic.py --mode server --tcp-port 8080 --udp-port 8081

    # 攻击端
    python scripts/sim_traffic.py --mode normal    --target 192.168.70.1 --duration 15
    python scripts/sim_traffic.py --mode burst     --target 192.168.70.1 --duration 15 --threads 16
    python scripts/sim_traffic.py --mode udp_flood --target 192.168.70.1 --duration 15
    python scripts/sim_traffic.py --mode syn_flood --target 192.168.70.1 --count 60

注意
----
* ``udp_flood`` 默认打 9999（**不要**在靶机监听该 UDP 端口，否则会有回包）；
* ``syn_flood`` 需要 scapy 与原始套接字权限（Linux 用 sudo，Windows 用管理员 + Npcap）；
* 所有模式都会在结束时打印一张可直接抄进论文的统计表。
"""

from __future__ import annotations

import argparse
import math
import os
import random
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# 可选依赖
# --------------------------------------------------------------------------- #
try:
    from scapy.all import IP, TCP, Raw, send as scapy_send  # type: ignore

    SCAPY_AVAILABLE = True
except Exception:  # pragma: no cover - 仅缺依赖时触发
    IP = TCP = Raw = None  # type: ignore
    SCAPY_AVAILABLE = False


# --------------------------------------------------------------------------- #
# 统计模型
# --------------------------------------------------------------------------- #
@dataclass
class TrafficStats:
    """一次测试的汇总数据，直接对应论文第 5 章的测试表。"""

    mode: str = ""
    target: str = ""
    port: int = 0
    duration: float = 0.0
    sessions: int = 0
    requests: int = 0
    packets_sent: int = 0
    bytes_sent: int = 0
    bytes_recv: int = 0
    errors: int = 0
    packets_exact: bool = False  # True=精确计数，False=按应用层估算
    started_at: float = 0.0
    finished_at: float = 0.0
    note: str = ""

    @property
    def elapsed(self) -> float:
        if self.finished_at <= self.started_at:
            return 0.0
        return self.finished_at - self.started_at

    @property
    def pps(self) -> float:
        return self.packets_sent / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def mbps(self) -> float:
        return (self.bytes_sent * 8 / 1e6) / self.elapsed if self.elapsed > 0 else 0.0


def _iface_counters() -> Optional[Tuple[int, int]]:
    """读取本机累计发送包数/字节数（psutil 优先，Linux 回退 /proc/net/dev）。"""
    try:
        import psutil  # type: ignore

        counters = psutil.net_io_counters()
        return int(counters.packets_sent), int(counters.bytes_sent)
    except Exception:
        pass

    proc_net_dev = "/proc/net/dev"
    if os.path.exists(proc_net_dev):
        try:
            packets = 0
            byte_count = 0
            with open(proc_net_dev, "r", encoding="utf-8") as fp:
                lines = fp.readlines()[2:]
            for line in lines:
                fields = line.split(":")[1].split()
                byte_count += int(fields[0])
                packets += int(fields[1])
            return packets, byte_count
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------- #
# 靶机：TCP 回显 + UDP echo
# --------------------------------------------------------------------------- #
def run_server(listen: str, tcp_port: int, udp_port: int, payload_kb: int = 64) -> int:
    """启动轻量靶机服务，保证正常流量"有去有回、非零载荷"。

    TCP 协议：客户端发任意请求 -> 服务端回 ``[4 字节大端长度][payload]``。
    用长度前缀而不是"发完就断"，可以让客户端读到确定字节数，避免 recv 阻塞。
    """
    payload = b"X" * (payload_kb * 1024)
    header_len = struct.pack("!I", len(payload))
    stop = threading.Event()
    conn_count = {"tcp": 0, "udp": 0}
    lock = threading.Lock()

    def handle_tcp(conn: socket.socket, addr) -> None:
        try:
            with conn:
                conn.settimeout(10.0)
                while not stop.is_set():
                    data = conn.recv(65536)
                    if not data:
                        break
                    conn.sendall(header_len + payload)
                    with lock:
                        conn_count["tcp"] += 1
        except Exception:
            pass

    def tcp_loop() -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((listen, tcp_port))
            srv.listen(256)
            srv.settimeout(0.5)
        except Exception as exc:
            print(f"[靶机] TCP {tcp_port} 监听失败: {exc}")
            return

        while not stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except Exception:
                continue
            threading.Thread(target=handle_tcp, args=(conn, addr), daemon=True).start()
        srv.close()

    def udp_loop() -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind((listen, udp_port))
            sock.settimeout(0.5)
        except Exception as exc:
            print(f"[靶机] UDP {udp_port} 监听失败: {exc}")
            return

        while not stop.is_set():
            try:
                data, addr = sock.recvfrom(65536)
            except socket.timeout:
                continue
            except Exception:
                continue
            try:
                sock.sendto(b"echo:" + data[:1024], addr)
                with lock:
                    conn_count["udp"] += 1
            except Exception:
                pass
        sock.close()

    threading.Thread(target=tcp_loop, name="tcp-target", daemon=True).start()
    threading.Thread(target=udp_loop, name="udp-target", daemon=True).start()

    print("=" * 78)
    print("靶机服务已启动（Ctrl+C 退出）")
    print("=" * 78)
    print(f"  TCP 监听 : {listen}:{tcp_port}   响应载荷 {payload_kb} KB / 次")
    print(f"  UDP 监听 : {listen}:{udp_port}   回显模式")
    print(f"  提示     : normal/burst 打 TCP {tcp_port}；udp_flood 请打未监听的端口（如 9999）")
    print("=" * 78)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop.set()
        print(f"\n[靶机] 已停止 | TCP 响应 {conn_count['tcp']} 次 | UDP 回显 {conn_count['udp']} 次")
    return 0


# --------------------------------------------------------------------------- #
# 工具：精确读固定字节
# --------------------------------------------------------------------------- #
def _recv_exact(sock: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("对端提前关闭连接")
        buf.extend(chunk)
    return bytes(buf)


def _one_session(target: str, port: int, timeout: float = 6.0) -> Tuple[int, int]:
    """一次完整的 TCP 请求/响应，返回 (发送字节, 接收字节)。"""
    request = b"GET /payload HTTP/1.0\r\nHost: sim\r\nX-Sim: 1\r\n\r\n"
    with socket.create_connection((target, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(request)
        header = _recv_exact(sock, 4)
        size = struct.unpack("!I", header)[0]
        if size <= 0 or size > 64 * 1024 * 1024:
            raise ValueError(f"响应长度异常: {size}")
        body = _recv_exact(sock, size)
    return len(request), len(body)


# --------------------------------------------------------------------------- #
# 模式 1：正常业务流量
# --------------------------------------------------------------------------- #
def run_normal(target: str, port: int, duration: float, threads: int, seed: int) -> TrafficStats:
    """多个正常 TCP 会话，每个会话完成完整双向请求/响应（>=4 包、非零载荷）。"""
    stats = TrafficStats(mode="normal", target=target, port=port, duration=duration)
    stats.started_at = time.time()
    stop_at = stats.started_at + duration
    lock = threading.Lock()

    def worker(index: int) -> None:
        while time.time() < stop_at:
            try:
                sent, recv = _one_session(target, port)
                with lock:
                    stats.sessions += 1
                    stats.requests += 1
                    stats.bytes_sent += sent
                    stats.bytes_recv += recv
            except Exception:
                with lock:
                    stats.errors += 1
                time.sleep(0.08)
            time.sleep(0.05 + random.random() * 0.10)

    threads_list = [
        threading.Thread(target=worker, args=(i,), daemon=True) for i in range(max(1, threads))
    ]
    for t in threads_list:
        t.start()
    for t in threads_list:
        t.join(timeout=duration + 10)

    stats.finished_at = time.time()
    # 估算包数：握手 3 + 请求 1 + 响应分片 + FIN/ACK 4
    resp_packets = math.ceil(stats.bytes_recv / 1460) if stats.bytes_recv else 0
    stats.packets_sent = stats.sessions * (3 + 1 + 4) + stats.requests + resp_packets
    stats.note = "正常会话（双向、非零载荷），包数为按会话数估算"
    return stats


# --------------------------------------------------------------------------- #
# 模式 2：正常突发大流量
# --------------------------------------------------------------------------- #
def run_burst(
    target: str, port: int, duration: float, threads: int, payload_kb: int, seed: int
) -> TrafficStats:
    """高并发合法大载荷传输，模拟业务高峰 / 大文件下载。

    与 normal 的区别：并发更高、单会话请求更密集，流量规模接近小型 DDoS，
    但每一次请求都有合法响应 —— 用它验证"大流量 != 攻击"，即低误报能力。
    """
    stats = TrafficStats(mode="burst", target=target, port=port, duration=duration)
    stats.started_at = time.time()
    stop_at = stats.started_at + duration
    lock = threading.Lock()

    def worker(index: int) -> None:
        while time.time() < stop_at:
            try:
                sent, recv = _one_session(target, port)
                with lock:
                    stats.sessions += 1
                    stats.requests += 1
                    stats.bytes_sent += sent
                    stats.bytes_recv += recv
            except Exception:
                with lock:
                    stats.errors += 1
                time.sleep(0.02)

    workers = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(max(1, threads))]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=duration + 10)

    stats.finished_at = time.time()
    resp_packets = math.ceil(stats.bytes_recv / 1460) if stats.bytes_recv else 0
    stats.packets_sent = stats.sessions * (3 + 1 + 4) + stats.requests + resp_packets
    stats.note = f"突发并发 x{threads}，单次响应 {payload_kb} KB（靶机 payload 决定），包数为估算"
    return stats


# --------------------------------------------------------------------------- #
# 模式 3：UDP 洪泛（触发 LightGBM 白盒引擎）
# --------------------------------------------------------------------------- #
def run_udp_flood(
    target: str, port: int, duration: float, flows: int, pps_per_flow: int, payload: int
) -> TrafficStats:
    """同一源 IP、多条源端口不同的 UDP 流，每条流持续发送大包且无回包。

    纯 socket 实现（不需要 root / scapy）：每个 socket 绑定独立源端口即形成独立五元组，
    目标端口不监听时不会产生任何同协议回包，``tot_bwd_pkts`` 恒为 0。
    """
    stats = TrafficStats(mode="udp_flood", target=target, port=port, duration=duration)
    stats.started_at = time.time()
    stop_at = stats.started_at + duration
    lock = threading.Lock()
    payload_bytes = b"F" * payload

    def flow_worker(index: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("", 0))  # 独立源端口 -> 独立流
            sock.setblocking(False)
        except Exception:
            sock.close()
            return

        interval = 1.0 / max(1, pps_per_flow)
        sent_pkts = 0
        sent_bytes = 0
        while time.time() < stop_at:
            t0 = time.perf_counter()
            try:
                sock.sendto(payload_bytes, (target, port))
                sent_pkts += 1
                sent_bytes += payload
            except BlockingIOError:
                pass
            except OSError:
                pass
            sleep_for = interval - (time.perf_counter() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)

        sock.close()
        with lock:
            stats.packets_sent += sent_pkts
            stats.bytes_sent += sent_bytes
            stats.sessions += 1

    workers = [threading.Thread(target=flow_worker, args=(i,), daemon=True) for i in range(max(1, flows))]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=duration + 10)

    stats.finished_at = time.time()
    stats.packets_exact = True
    stats.note = f"{flows} 条 UDP 流 x {pps_per_flow} pps，单包 {payload} B，无回包"
    return stats


# --------------------------------------------------------------------------- #
# 模式 4：零载荷 SYN 洪水（触发规则兜底引擎）
# --------------------------------------------------------------------------- #
def run_syn_flood(
    target: str, port: int, count: int, duration: float, src_ip: Optional[str]
) -> TrafficStats:
    """构造 count 条随机源端口的零载荷 TCP SYN 单包流。

    这些流会被阶段四的准入过滤挡在模型之外（零载荷 + 无回包），只走规则引擎的
    窗口频次判定 —— 这正是方案 A 要验证的路径。
    """
    if not SCAPY_AVAILABLE:
        raise RuntimeError(
            "syn_flood 需要 scapy 构造原始 SYN 包。\n"
            "  Linux : pip install scapy && sudo python scripts/sim_traffic.py --mode syn_flood ...\n"
            "  或直接用 hping3: sudo hping3 -S -p %d --rand-source -c %d %s" % (port, count, target)
        )

    stats = TrafficStats(mode="syn_flood", target=target, port=port, duration=duration)
    stats.started_at = time.time()

    packets = []
    used_ports = set()
    for _ in range(max(1, count)):
        sport = random.randint(1024, 65535)
        while sport in used_ports and len(used_ports) < 64000:
            sport = random.randint(1024, 65535)
        used_ports.add(sport)
        ip_layer = IP(dst=target, src=src_ip) if src_ip else IP(dst=target)
        packets.append(ip_layer / TCP(sport=sport, dport=port, flags="S"))

    # 按 duration 均匀铺开，避免一瞬打完导致目标来不及形成多个窗口
    interval = duration / max(len(packets), 1)
    sent = 0
    try:
        scapy_send(packets, inter=interval, verbose=False)
        sent = len(packets)
    except Exception as exc:
        raise RuntimeError(
            f"发送 SYN 失败（通常是权限不足）: {exc}\n"
            "  Linux : sudo 运行；Windows : 管理员终端 + Npcap"
        ) from exc

    stats.packets_sent = sent
    stats.bytes_sent = sent * 40  # IP 20 + TCP 20，零载荷
    stats.sessions = sent
    stats.requests = sent
    stats.packets_exact = True
    stats.finished_at = time.time()
    stats.note = (
        f"{sent} 条零载荷 SYN 单包流（随机源端口），源 IP {'伪造 ' + src_ip if src_ip else '本机'}"
    )
    return stats


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def print_report(stats: TrafficStats) -> None:
    """打印可直接抄进论文第 5 章的测试汇总。"""
    print()
    print("=" * 78)
    print("测试汇总（可直接用于论文第 5 章）")
    print("=" * 78)
    rows = [
        ("测试模式", stats.mode),
        ("目标地址", f"{stats.target}:{stats.port}"),
        ("持续时长", f"{stats.elapsed:.2f} s"),
        ("总发包数", f"{stats.packets_sent:,}" + ("" if stats.packets_exact else " （估算）")),
        ("发送字节", f"{stats.bytes_sent:,} B ({stats.bytes_sent / 1024 / 1024:.2f} MB)"),
        ("接收字节", f"{stats.bytes_recv:,} B ({stats.bytes_recv / 1024 / 1024:.2f} MB)"),
        ("平均速率", f"{stats.pps:,.1f} pps"),
        ("发送带宽", f"{stats.mbps:.2f} Mbps"),
        ("会话 / 流数", f"{stats.sessions:,}"),
        ("失败次数", f"{stats.errors:,}"),
    ]
    for key, value in rows:
        print(f"  {key:<10s}: {value}")
    if stats.note:
        print(f"  {'说明':<10s}: {stats.note}")
    print("=" * 78)

    if stats.mode == "normal":
        print("  验收点: 大屏 attack_flows 应为 0（绿线抬升、无红色告警）")
    elif stats.mode == "burst":
        print("  验收点: 大载荷并发下 attack_flows 仍为 0 —— 证明不是'流量大就报攻击'")
    elif stats.mode == "udp_flood":
        print("  验收点: 第 1 个窗口应被连续判定拦截，第 2 个窗口出现蓝色【LightGBM 白盒】告警")
    elif stats.mode == "syn_flood":
        print("  验收点: 零载荷流不送模型，应直接出现橙色【规则兜底】告警")
    print()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
DEFAULT_PORTS: Dict[str, int] = {
    "normal": 8080,
    "burst": 8080,
    "udp_flood": 9999,  # 故意选一个不监听的端口，保证无回包
    "syn_flood": 8080,
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="阶段六: DDoS 检测系统端到端模拟流量（正常/突发/UDP 洪泛/SYN 洪水/靶机）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["server", "normal", "burst", "udp_flood", "syn_flood"],
        help="运行模式",
    )
    parser.add_argument("--target", default="127.0.0.1", help="靶机 IP")
    parser.add_argument("--port", type=int, default=None, help="目标端口（默认按模式决定）")
    parser.add_argument("--duration", type=float, default=15.0, help="持续秒数")
    parser.add_argument("--threads", type=int, default=8, help="normal/burst 的并发线程数")
    parser.add_argument("--flows", type=int, default=8, help="udp_flood 的并发流数")
    parser.add_argument("--pps-per-flow", type=int, default=200, help="udp_flood 每条流的目标 pps")
    parser.add_argument("--payload", type=int, default=1400, help="udp_flood 单包字节数")
    parser.add_argument("--count", type=int, default=60, help="syn_flood 的 SYN 流数量")
    parser.add_argument("--src-ip", default=None, help="syn_flood 的伪造源 IP（可选）")
    parser.add_argument("--listen", default="0.0.0.0", help="server 模式监听地址")
    parser.add_argument("--tcp-port", type=int, default=8080, help="server 模式 TCP 端口")
    parser.add_argument("--udp-port", type=int, default=8081, help="server 模式 UDP 端口")
    parser.add_argument("--payload-kb", type=int, default=64, help="server 模式单次响应载荷大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    args = parse_args(argv)
    random.seed(args.seed)

    if args.mode == "server":
        return run_server(args.listen, args.tcp_port, args.udp_port, args.payload_kb)

    port = args.port if args.port is not None else DEFAULT_PORTS[args.mode]

    print("=" * 78)
    print(f"模拟流量: mode={args.mode} target={args.target}:{port} duration={args.duration}s")
    print("=" * 78)

    try:
        if args.mode == "normal":
            stats = run_normal(args.target, port, args.duration, args.threads, args.seed)
        elif args.mode == "burst":
            stats = run_burst(
                args.target, port, args.duration, args.threads, args.payload_kb, args.seed
            )
        elif args.mode == "udp_flood":
            stats = run_udp_flood(
                args.target, port, args.duration, args.flows, args.pps_per_flow, args.payload
            )
        elif args.mode == "syn_flood":
            stats = run_syn_flood(args.target, port, args.count, args.duration, args.src_ip)
        else:  # pragma: no cover
            raise ValueError(f"未知模式: {args.mode}")
    except KeyboardInterrupt:
        print("\n[中断] 用户中止")
        return 130
    except Exception as exc:
        print(f"\n[错误] {exc}")
        return 1

    print_report(stats)

    if stats.errors and stats.sessions == 0:
        print("[提示] 全部请求失败，请确认靶机已启动:")
        print(f"       python scripts/sim_traffic.py --mode server --tcp-port {args.tcp_port}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
