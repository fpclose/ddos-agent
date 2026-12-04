#!/usr/bin/env python3
"""从外部主机发送伪造源 IP 的零载荷 SYN，模拟真实 SYN 扫描。

Windows 目标会向伪造源回 SYN-ACK，但那个地址在局域网里不存在（ARP 失败），
所以抓包侧只能看到去程 SYN、看不到任何回包 —— 正好满足规则引擎
"零载荷 + 无回包" 的判定条件。

用法（Ubuntu root）：
    python3 syn_spoof.py 192.168.70.1 8083 192.168.70.250 60
"""
import random
import socket
import struct
import sys
import time


def checksum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        total += (data[i] << 8) + data[i + 1]
    total = (total >> 16) + (total & 0xFFFF)
    total += total >> 16
    return ~total & 0xFFFF


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "192.168.70.1"
    dport = int(sys.argv[2]) if len(sys.argv) > 2 else 8083
    src_ip = sys.argv[3] if len(sys.argv) > 3 else "192.168.70.250"
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 60

    sock = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_RAW)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_HDRINCL, 1)

    sent = 0
    for i in range(count):
        sport = 20000 + i
        # TCP 头：20 字节，flags=0x02(SYN)，无载荷
        tcp = struct.pack("!HHIIBBHHH", sport, dport, 0, 0, 5 << 4, 0x02, 8192, 0, 0)
        pseudo = struct.pack(
            "!4s4sBBH", socket.inet_aton(src_ip), socket.inet_aton(target), 0, 6, len(tcp)
        )
        tcp_csum = checksum(pseudo + tcp)
        tcp = struct.pack("!HHIIBBHHH", sport, dport, 0, 0, 5 << 4, 0x02, 8192, 0, tcp_csum)

        ip = struct.pack(
            "!BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp), 0, 0, 64, 6, 0,
            socket.inet_aton(src_ip), socket.inet_aton(target),
        )
        ip = struct.pack(
            "!BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp), 0, 0, 64, 6, checksum(ip),
            socket.inet_aton(src_ip), socket.inet_aton(target),
        )
        try:
            sock.sendto(ip + tcp, (target, 0))
            sent += 1
        except OSError as exc:
            print("send error:", exc)
        time.sleep(0.05)

    print(f"sent {sent} spoofed SYN from {src_ip} -> {target}:{dport}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
