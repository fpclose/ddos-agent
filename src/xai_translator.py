#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段三：SHAP 归因计算与自然语言翻译引擎。

把 LightGBM + TreeSHAP 的数值输出，翻译成运维人员能直接执行的中文结论。
这是整个系统解决"模型黑盒"问题的地方。

设计要点
--------
1. **严格区分 log-odds 与概率**
   LightGBM 二分类的 TreeSHAP 输出位于 log-odds 空间，满足恒等式::

       sigmoid(sum(shap_i) + expected_value) == predict_proba(x)[1]

   SHAP 值不可直接当概率相加。本模块在 ``explain_math`` 里给出校验结果，
   阶段五前端展示的是"贡献占比"而不是"概率"。

2. **正向贡献占比**
   只有把概率往上推的 SHAP 值才计入分母::

       pct_i = shap_i / sum(max(shap_j, 0))

   分母为 0 时退化为全零，避免除零。

3. **双语对照的领域语义字典**
   ``FEATURE_SEMANTICS`` 覆盖 12 维全部特征，每项含 ``cn_name`` /
   ``high_desc`` / ``low_desc`` / ``advice``。句子由"当前值 vs 正常基线
   (mean / p95)"与"网络行为解释"动态拼装，不是模板填空。

4. **模型告警与规则告警同构**
   阶段四的规则兜底（零载荷 SYN 频次窗口）走 ``explain_rule_alert``，
   返回与 ``explain_flow`` 完全一致的字段，前端可以无差别渲染。

用法
----
    python src/xai_translator.py                  # 自检：攻击样本 + 正常样本
    python src/xai_translator.py --threshold 0.9

    from xai_translator import DDoSExplainer
    exp = DDoSExplainer()
    result = exp.explain_flow({...12 维...})
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

# shap 0.4x~0.5x 对 LightGBM 二分类的 shap_values 返回形态变过，会刷一条 UserWarning。
# 本模块三种形态都做了兼容，警告无信息量，静音以免污染服务端日志/前端采集。
warnings.filterwarnings("ignore", message=".*shap values output has changed.*")
warnings.filterwarnings("ignore", category=UserWarning, module="shap.*")

# 12 维特征契约的单一真源
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_cleaner import FEATURES, FEATURE_META  # noqa: E402

# --------------------------------------------------------------------------- #
# 默认路径与常量
# --------------------------------------------------------------------------- #
DEFAULT_MODEL = PROJECT_ROOT / "models" / "lgbm_ddos.pkl"
DEFAULT_EXPLAINER = PROJECT_ROOT / "models" / "shap_explainer.pkl"
DEFAULT_BASELINE = PROJECT_ROOT / "models" / "feature_baseline.json"
DEFAULT_TEST = PROJECT_ROOT / "data" / "processed" / "test_ddos.parquet"
DEFAULT_THRESHOLD = 0.95

UNIT_CN: Dict[str, str] = {
    "us": "微秒",
    "packets": "个包",
    "bytes": "字节",
    "bytes/s": "字节/秒",
    "packets/s": "包/秒",
    "count": "次",
    "ratio": "",
    "code": "",
}

PROTOCOL_CN: Dict[int, str] = {
    0: "HOPOPT",
    1: "ICMP",
    6: "TCP",
    17: "UDP",
    41: "IPv6",
    47: "GRE",
    50: "ESP",
    132: "SCTP",
}

# --------------------------------------------------------------------------- #
# 12 维纯单向特征的运维语义字典
#   cn_name   : 运维看得懂的中文名
#   high_desc : 该指标显著偏高时的网络行为含义
#   low_desc  : 该指标显著偏低时的网络行为含义
#   advice    : 对应的处置动作
# --------------------------------------------------------------------------- #
FEATURE_SEMANTICS: Dict[str, Dict[str, str]] = {
    "flow_duration": {
        "cn_name": "流持续时间",
        "unit": "us",
        "high_desc": "单条流维持时间过长，常见于慢速攻击、连接长期占用或僵尸网络心跳保活",
        "low_desc": "单条流维持时间极短，符合端口扫描、单包洪泛或一次性探测的快速建连特征",
        "advice": "对该源 IP 限制并发连接数与新建速率，并设置空闲连接超时",
    },
    "tot_fwd_pkts": {
        "cn_name": "入向包数",
        "unit": "packets",
        "high_desc": "单条流内入向报文数远超正常业务，符合暴力发包或洪泛特征",
        "low_desc": "入向报文极少，多为单包探测或扫描试探",
        "advice": "对该源 IP 启用包速率(PPS)限制，并核查是否为自动化攻击工具",
    },
    "totlen_fwd_pkts": {
        "cn_name": "入向载荷字节数",
        "unit": "bytes",
        "high_desc": "入向载荷总量偏大，可能是上传型滥用或大包洪泛持续占用带宽",
        "low_desc": "入向几乎没有有效载荷，符合零载荷 SYN 探测、端口扫描特征",
        "advice": "对零载荷 TCP 流建立频次阈值告警，并对异常上行流量做整形",
    },
    "fwd_pkt_len_max": {
        "cn_name": "入向最大包长",
        "unit": "bytes",
        "high_desc": "出现接近 MTU 的大包，符合大包洪泛或放大攻击的响应特征",
        "low_desc": "最大包长也很小，说明全部是小包，典型的小包高频洪泛",
        "advice": "按报文长度分布下发 ACL，抑制异常大包的突发",
    },
    "fwd_pkt_len_mean": {
        "cn_name": "入向平均包长",
        "unit": "bytes",
        "high_desc": "平均包长偏大，接近链路 MTU，符合批量传输或大包洪泛特征",
        "low_desc": "平均包长很小，是小包高频洪泛(如 DNS/NTP 查询)的典型表现",
        "advice": "按报文长度分布下发 ACL，抑制异常小包的突发",
    },
    "fwd_pkt_len_std": {
        "cn_name": "入向包长标准差",
        "unit": "bytes",
        "high_desc": "包长离散度大、载荷内容混杂，可能为多阶段攻击或多协议混合流量",
        "low_desc": "包长高度一致，是机器批量生成的同构报文，攻击工具特征明显",
        "advice": "结合包长熵值识别自动化工具，对同构报文做速率限制",
    },
    "fwd_pkts_s": {
        "cn_name": "入向包速率",
        "unit": "packets/s",
        "high_desc": "入向包速率(PPS)异常高，是典型的包速率型洪泛",
        "low_desc": "入向包速率极低但连接数量多，符合慢速攻击或连接耗尽型攻击",
        "advice": "在边缘设备启用 PPS 限速，并对单源并发连接数设置上限",
    },
    "fwd_byts_s": {
        "cn_name": "入向字节速率",
        "unit": "bytes/s",
        "high_desc": "入向字节速率远超正常业务水平，是带宽耗尽型 DDoS 的直接信号",
        "low_desc": "入向字节速率极低，可能是慢速攻击，虽不占带宽但会耗尽连接表",
        "advice": "启用基于带宽的限速与清洗，并对低速率长连接做连接数配额",
    },
    "syn_flag_cnt": {
        "cn_name": "SYN 标志位计数",
        "unit": "count",
        "high_desc": "SYN 报文集中出现，是 SYN 洪水或端口扫描的直接证据",
        "low_desc": "未观察到 SYN 报文，或属于 UDP/ICMP 等无连接协议流量",
        "advice": "启用 SYN Cookie 与半开连接数限制，必要时下调 SYN 重传次数",
    },
    "ack_flag_cnt": {
        "cn_name": "ACK 标志位计数",
        "unit": "count",
        "high_desc": "ACK 报文密集，可能是 ACK 洪水，或已建立连接的批量请求",
        "low_desc": "几乎无 ACK 报文，握手未完成，属半开连接型流量",
        "advice": "校验 ACK 与会话的对应关系，丢弃无归属会话的 ACK 报文",
    },
    "rst_flag_cnt": {
        "cn_name": "RST 标志位计数",
        "unit": "count",
        "high_desc": "RST 报文集中出现，可能是重置攻击、扫描探测或服务端主动拒绝连接",
        "low_desc": "未出现 RST 报文，连接未被强制中断",
        "advice": "追踪 RST 报文来源，排查是否存在会话劫持或后端服务异常",
    },
    "protocol": {
        "cn_name": "协议号",
        "unit": "code",
        "high_desc": "流量集中在 UDP(17) 等无连接协议上，是反射放大攻击最常用的载体",
        "low_desc": "流量集中在 ICMP(1) 等控制协议上，可能是 ICMP 洪泛或隧道滥用",
        "advice": "按协议类型启用差异化防护策略，对非业务必需的协议直接丢弃",
    },
}

assert set(FEATURE_SEMANTICS) == set(FEATURES), "语义字典必须覆盖 12 维契约"
GENERIC_ADVICE: List[str] = [
    "在边界设备对该源 IP 启用限速与流量清洗，并保留原始报文用于取证",
    "联动防火墙/WAF 下发临时封禁策略，观察 5 分钟后评估是否解封",
    "核查同网段其他主机是否存在相同流量特征，排除横向扩散",
]

# --------------------------------------------------------------------------- #
# 规则兜底告警的语义（阶段四的方案 A）
# --------------------------------------------------------------------------- #
RULE_SEMANTICS: Dict[str, Dict[str, Any]] = {
    "syn_flood_zero_payload": {
        "cn_name": "零载荷 SYN 洪水",
        "desc": "窗口内零载荷纯 SYN(SYN=1/ACK=0/FIN=0) 流数量异常，且纯 SYN 占比或源端口"
                "信息熵显著偏高，符合 SYN 半开连接洪泛（源端口随机化）特征",
        "advice": [
            "对该源 IP 启用 SYN Cookie 与半开连接数限制",
            "在边缘设备限制新建连接速率(PPS)，并封禁该源 10 分钟",
            "核查是否为端口扫描，必要时联动防火墙阻断整个网段",
        ],
    },
    "udp_flood_rate": {
        "cn_name": "UDP 洪泛超限",
        "desc": "UDP 报文的包速率/字节速率超过窗口阈值，符合带宽型洪泛特征",
        "advice": [
            "启用 UDP 反射放大防护，丢弃非业务必需端口的 UDP 流量",
            "对该源 IP 限速并开启带宽清洗",
            "核查 DNS/NTP/SNMP 等反射器是否被利用",
        ],
    },
    "conn_exhaust": {
        "cn_name": "连接耗尽",
        "desc": "单源并发连接数超过阈值，连接表接近打满，符合连接耗尽型攻击特征",
        "advice": [
            "限制单源并发连接数，缩短 TIME_WAIT 回收时间",
            "扩容连接跟踪表并开启 SYN Cookie",
            "对异常源 IP 做连接配额与临时封禁",
        ],
    },
}

STATS_LABEL: Dict[str, str] = {
    "window_sec": "统计窗口(秒)",
    "zero_payload_tcp_flows": "零载荷 TCP 流数",
    "flow_threshold": "流数阈值",
    "src_ip": "源 IP",
    "dst_ip": "目的 IP",
    "pps": "包速率(pps)",
    "pkt_threshold": "包速率阈值",
    "conn_count": "并发连接数",
    "conn_threshold": "连接数阈值",
    "syn_count": "SYN 报文数",
    "matched_by": "命中维度",
    "active_links": "同期活跃连接",
    "zero_payload_ratio": "零载荷占比",
    "src_port_entropy": "源端口信息熵(bit)",
    "syn_ratio": "纯 SYN 占比",
    "tcp_pkts": "入向 TCP 包数",
    "target_ip": "防护目标",
}


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sigmoid(x: float) -> float:
    """数值稳定的 sigmoid（log-odds -> 概率）。"""
    x = max(min(float(x), 700.0), -700.0)
    return 1.0 / (1.0 + math.exp(-x))


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """打印终端对齐的表格（中文按 2 列宽计算）。"""
    cells = [[str(c) for c in row] for row in rows]
    widths = []
    for idx, head in enumerate(headers):
        w = _display_width(str(head))
        for row in cells:
            w = max(w, _display_width(row[idx]))
        widths.append(w)

    def pad(text: str, width: int) -> str:
        return text + " " * (width - _display_width(text))

    print("  " + "  ".join(pad(str(h), w) for h, w in zip(headers, widths)))
    print("  " + "  ".join("-" * w for w in widths))
    for row in cells:
        print("  " + "  ".join(pad(c, w) for c, w in zip(row, widths)))


# --------------------------------------------------------------------------- #
# 核心解释器
# --------------------------------------------------------------------------- #
class DDoSExplainer:
    """加载模型 + SHAP 解释器 + 正常流量基线，输出中文白盒告警。"""

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        explainer_path: Optional[str | Path] = None,
        baseline_path: Optional[str | Path] = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_MODEL)
        self.explainer_path = Path(explainer_path or DEFAULT_EXPLAINER)
        self.baseline_path = Path(baseline_path or DEFAULT_BASELINE)
        self.threshold = float(threshold)

        for path in (self.model_path, self.explainer_path, self.baseline_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"缺少阶段二/一产物: {path}\n"
                    "请先执行 `python src/data_cleaner.py` 与 `python src/train_model.py`。"
                )

        self.model = joblib.load(self.model_path)
        self.explainer = joblib.load(self.explainer_path)
        with self.baseline_path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)

        feature_order = list(payload.get("feature_order", []))
        if feature_order != FEATURES:
            raise ValueError(
                "feature_baseline.json 的特征顺序与 12 维契约不一致，请重跑阶段一。\n"
                f"基线: {feature_order}\n契约: {FEATURES}"
            )

        self.baseline_meta: Dict[str, Any] = payload.get("meta", {})
        self.baseline_stats: Dict[str, Dict[str, float]] = payload["baseline"]
        self.base_value = float(np.ravel(self.explainer.expected_value)[-1])

        if getattr(self.model, "n_features_", len(FEATURES)) != len(FEATURES):
            raise ValueError(f"模型输入维度 {self.model.n_features_} 与 12 维契约不符")

        # 语义字典与基线的一致性检查：缺字段会直接导致解释失真的地方，早失败
        missing = [f for f in FEATURES if f not in self.baseline_stats]
        if missing:
            raise ValueError(f"基线缺少特征: {missing}")

    # ------------------------------------------------------------------ #
    # 输入构造与 SHAP
    # ------------------------------------------------------------------ #
    def _build_row(self, feature_dict: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
        """按 12 维固定顺序构造单行输入；缺失字段填 0 并记录（便于排查上游 bug）。"""
        row = np.zeros(len(FEATURES), dtype=np.float64)
        missing: List[str] = []
        for idx, name in enumerate(FEATURES):
            raw = feature_dict.get(name)
            if raw is None:
                missing.append(name)
                continue
            try:
                row[idx] = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"特征 {name} 的值无法转为数值: {raw!r}") from exc
        return row, missing

    def _shap_values(self, row: np.ndarray) -> np.ndarray:
        """计算单行 SHAP 值，统一返回 (16,) 的攻击类贡献。"""
        raw = self.explainer.shap_values(row.reshape(1, -1))
        if isinstance(raw, list):
            values = np.asarray(raw[1], dtype=np.float64)
        else:
            values = np.asarray(raw, dtype=np.float64)
            if values.ndim == 3:  # (n_samples, n_features, n_classes)
                values = values[:, :, 1]

        values = np.ravel(values)
        if values.shape != (len(FEATURES),):
            raise ValueError(f"SHAP 输出形状异常: {values.shape}，期望 {(len(FEATURES),)}")
        return values

    # ------------------------------------------------------------------ #
    # 数值 -> 中文
    # ------------------------------------------------------------------ #
    @staticmethod
    def _num(value: float) -> str:
        if value == 0:
            return "0"
        abs_v = abs(value)
        if abs_v >= 1e6:
            return f"{value:.2e}"
        if abs_v >= 1000:
            return f"{value:,.0f}"
        if abs_v >= 1:
            return f"{value:.2f}"
        return f"{value:.4f}"

    def _unit_of(self, feature: str) -> str:
        return UNIT_CN.get(FEATURE_SEMANTICS[feature]["unit"], "")

    @staticmethod
    def _qty(num_text: str, unit: str) -> str:
        """数字 + 单位拼接；无量纲特征(比值/协议号)不留多余空格。"""
        return f"{num_text} {unit}" if unit else num_text

    @classmethod
    def _of_phrase(cls, num_text: str, unit: str) -> str:
        """生成"…的 "前缀短语：有单位时紧跟单位，无量纲时数字后留空格。"""
        return f"{num_text} {unit}的 " if unit else f"{num_text} 的 "

    def _classify(self, feature: str, value: float, stats: Dict[str, float]) -> str:
        """判断当前值相对正常基线偏高 / 偏低 / 正常。"""
        mean = float(stats.get("mean", 0.0))
        median = float(stats.get("median", mean))
        p95 = float(stats.get("p95", mean))

        if feature == "protocol":
            return "normal"

        # 计数型(flag)特征：正常流量里恒为 0，出现即为异常
        if p95 <= 0 and mean <= 0:
            return "high" if value > 0 else "normal"

        if value > p95:
            return "high"
        if median > 0 and value < median * 0.5:
            return "low"
        if value == 0 and p95 > 0:
            return "low"
        return "normal"

    def _compare_phrase(self, feature: str, value: float, stats: Dict[str, float]) -> str:
        """生成"当前值 vs 正常均值/95分位"的对比短语。"""
        mean = float(stats["mean"])
        p95 = float(stats["p95"])
        unit = self._unit_of(feature)

        if feature == "protocol":
            proto = PROTOCOL_CN.get(int(value), "其他协议")
            return (
                f"当前协议为 {proto}({int(value)})，正常流量以 TCP(6)/UDP(17) 为主"
                f"（均值 {mean:.1f}，95 分位 {p95:.0f}）"
            )

        if abs(mean) < 1e-12:
            return (
                f"正常流量中该指标恒为 0（95 分位 {self._qty(self._num(p95), unit)}），"
                f"当前出现非零值 {self._qty(self._num(value), unit)}"
            )

        if value == 0:
            return (
                f"仅为正常均值 {self._of_phrase(self._num(mean), unit)}0%"
                f"（95 分位 {self._qty(self._num(p95), unit)}）"
            )

        ratio = value / mean
        if ratio >= 1:
            return (
                f"为正常均值 {self._of_phrase(self._num(mean), unit)}{ratio:.2f} 倍"
                f"（95 分位 {self._qty(self._num(p95), unit)}）"
            )
        return (
            f"仅为正常均值 {self._of_phrase(self._num(mean), unit)}{ratio * 100:.0f}%"
            f"（95 分位 {self._qty(self._num(p95), unit)}）"
        )

    def _reason_sentence(
        self,
        feature: str,
        value: float,
        shap_value: float,
        pct: float,
        suppress: bool = False,
    ) -> str:
        """把单个特征拼成一句运维能直接读懂的归因。"""
        sem = FEATURE_SEMANTICS[feature]
        stats = self.baseline_stats[feature]
        direction = self._classify(feature, value, stats)

        if direction == "high":
            behaviour = sem["high_desc"]
        elif direction == "low":
            behaviour = sem["low_desc"]
        else:
            behaviour = "处于正常波动区间，但与其它特征叠加后仍影响了判定"

        if suppress:
            tail = (
                f"该特征把攻击概率压低了 {abs(shap_value):.3f}（log-odds 空间），"
                "是本次判定为正常的重要依据。"
            )
        else:
            tail = (
                f"该特征把攻击概率向上推了 {shap_value:.3f}（log-odds 空间），"
                f"占全部正向贡献的 {pct:.1f}%。"
            )

        return (
            f"【{sem['cn_name']}】当前 "
            f"{self._qty(self._num(value), self._unit_of(feature))}，"
            f"{self._compare_phrase(feature, value, stats)}；{behaviour}。{tail}"
        )

    # ------------------------------------------------------------------ #
    # 对外接口 1：模型告警
    # ------------------------------------------------------------------ #
    def explain_flow(
        self,
        feature_dict: Dict[str, Any],
        threshold: Optional[float] = None,
        force_explain: bool = False,
    ) -> Dict[str, Any]:
        """对一条流做判定 + 归因，返回统一 JSON 结构。

        参数
        ----
        feature_dict  : 12 维特征字典（缺字段按 0 处理并在结果里标注）
        threshold     : 覆盖默认阈值（默认 0.85），阶段五按"低误报"策略可上调
        force_explain : 即使概率低于阈值也计算 SHAP（用于白盒演示/离线复核），
                        此时 ``is_attack`` 仍严格按阈值给出，不会被解释动作污染
        """
        thr = self.threshold if threshold is None else float(threshold)
        row, missing = self._build_row(feature_dict)
        prob = float(self.model.predict_proba(row.reshape(1, -1))[0, 1])
        is_attack = bool(prob >= thr)

        result: Dict[str, Any] = {
            "alert_id": self._new_alert_id(),
            "timestamp": _now_iso(),
            "source": "model",
            "is_attack": is_attack,
            "probability": round(prob, 8),
            "threshold": thr,
            "severity": "high" if prob >= 0.99 else "medium",
            "summary": "",
            "shap_chart_data": [],
            "human_readable_reasons": [],
            "disposal_advice": [],
            "explain_math": {},
        }
        if missing:
            result["missing_features"] = missing

        if not is_attack and not force_explain:
            result["summary"] = (
                f"LightGBM 判定为正常流量：攻击概率 {prob:.4%} 低于阈值 {thr:.2%}，"
                "不触发告警；为节省实时算力，本次不做 SHAP 归因。"
            )
            result["explain_math"] = {
                "expected_value_logodds": round(self.base_value, 6),
                "log_odds_total": round(math.log(max(prob, 1e-12) / max(1 - prob, 1e-12)), 6),
                "threshold_logodds": None,
                "reconstructed_probability": round(prob, 8),
                "math_consistent": True,
            }
            return result

        shap_values = self._shap_values(row)
        log_odds_total = float(shap_values.sum()) + self.base_value
        reconstructed = _sigmoid(log_odds_total)

        positive = np.clip(shap_values, 0.0, None)
        total_positive = float(positive.sum())
        if total_positive > 1e-12:
            pct = positive / total_positive * 100.0
        else:  # 理论上不会发生（prob 已达阈值），保留除零保护
            pct = np.zeros_like(shap_values)

        # ---- 前端图表数据：按 |SHAP| 取 Top-8 ----
        top_chart = np.argsort(-np.abs(shap_values))[:8]
        chart: List[Dict[str, Any]] = []
        for idx in top_chart:
            feature = FEATURES[idx]
            sem = FEATURE_SEMANTICS[feature]
            stats = self.baseline_stats[feature]
            shap_v = float(shap_values[idx])
            chart.append(
                {
                    "feature": feature,
                    "cn_name": sem["cn_name"],
                    "value": round(float(row[idx]), 6),
                    "baseline_mean": round(float(stats["mean"]), 6),
                    "baseline_p95": round(float(stats["p95"]), 6),
                    "shap_value": round(shap_v, 6),
                    "contribution_pct": round(float(pct[idx]), 2),
                    "direction": self._classify(feature, float(row[idx]), stats),
                    "impact": "attack" if shap_v > 0 else "benign",
                    "unit": sem["unit"],
                }
            )
        result["shap_chart_data"] = chart

        # ---- Top-3 归因：攻击走正向贡献，强制解释正常样本走"抑制项" ----
        if is_attack:
            positive_order = [int(i) for i in np.argsort(-shap_values) if shap_values[i] > 0][:3]
            reasons = [
                self._reason_sentence(
                    FEATURES[idx], float(row[idx]), float(shap_values[idx]), float(pct[idx])
                )
                for idx in positive_order
            ]
            if not reasons:  # 极端兜底：概率达标但无正向贡献
                reasons = ["模型判定为攻击，但各特征贡献均不显著，建议人工复核原始报文。"]
            result["human_readable_reasons"] = reasons
        else:
            suppress_order = [int(i) for i in np.argsort(shap_values) if shap_values[i] < 0][:3]
            result["human_readable_reasons"] = [
                self._reason_sentence(
                    FEATURES[idx], float(row[idx]), float(shap_values[idx]), 0.0, suppress=True
                )
                for idx in suppress_order
            ]

        # ---- 处置建议：优先用 Top-5 正贡献特征的建议，去重后不足则补通用项 ----
        advice: List[str] = []
        if is_attack:
            for idx in np.argsort(-shap_values):
                if shap_values[idx] <= 0:
                    continue
                item = FEATURE_SEMANTICS[FEATURES[idx]]["advice"]
                if item not in advice:
                    advice.append(item)
                if len(advice) >= 5:
                    break
            for item in GENERIC_ADVICE:
                if len(advice) >= 3:
                    break
                if item not in advice:
                    advice.append(item)
        else:
            advice = ["无需处置：该流量未达到攻击判定阈值，建议保持监控并保留采样窗口"]
        result["disposal_advice"] = advice

        if is_attack:
            top_names = "、".join(
                FEATURE_SEMANTICS[FEATURES[i]]["cn_name"] for i in positive_order
            ) or "多特征叠加"
            result["summary"] = (
                f"LightGBM 判定为 DDoS 攻击（置信度 {prob:.4%}，阈值 {thr:.0%}），"
                f"主要驱动特征：{top_names}。"
            )
        else:
            result["summary"] = (
                f"LightGBM 判定为正常流量（概率 {prob:.4%} 低于阈值 {thr:.2%}）；"
                "下方 SHAP 分解用于说明各特征如何抑制了攻击判定（白盒复核视角）。"
            )

        result["explain_math"] = {
            "expected_value_logodds": round(self.base_value, 6),
            "sum_shap_logodds": round(float(shap_values.sum()), 6),
            "log_odds_total": round(log_odds_total, 6),
            "reconstructed_probability": round(reconstructed, 8),
            "model_probability": round(prob, 8),
            "abs_diff": float(f"{abs(reconstructed - prob):.3e}"),
            "math_consistent": bool(abs(reconstructed - prob) < 1e-6),
            "positive_shap_sum": round(total_positive, 6),
        }
        return result

    # ------------------------------------------------------------------ #
    # 对外接口 2：规则兜底告警（阶段四方案 A）
    # ------------------------------------------------------------------ #
    def explain_rule_alert(self, rule_name: str, stats: Dict[str, Any]) -> Dict[str, Any]:
        """把规则引擎的命中事件包装成与模型告警同构的 JSON。

        用于阶段四的"零载荷 TCP 频次窗口"等兜底规则：这类攻击形态与正常流量
        在 12 维上高度重叠，单流模型置信度不足，需要规则层补位。
        """
        sem = RULE_SEMANTICS.get(rule_name, {})
        cn_name = sem.get("cn_name", rule_name)
        desc = sem.get("desc", "规则阈值被触发")
        advice = list(sem.get("advice", GENERIC_ADVICE[:2]))

        detail = "，".join(
            f"{STATS_LABEL.get(key, key)}={value}" for key, value in stats.items()
        )
        reason = (
            f"规则【{cn_name}】命中：{detail}；{desc}。"
            "该形态在 12 维纯单向特征上与正常流量高度重叠，单流模型无法稳定判定，"
            "因此由规则引擎兜底告警。"
        )

        return {
            "alert_id": self._new_alert_id(),
            "timestamp": _now_iso(),
            "source": "rule",
            "rule_name": rule_name,
            "is_attack": True,
            "probability": None,
            "threshold": self.threshold,
            "severity": "high",
            "summary": f"规则引擎命中【{cn_name}】，触发兜底告警（单流模型不参与该判定）。",
            "shap_chart_data": [],
            "human_readable_reasons": [reason],
            "disposal_advice": advice,
            "rule_stats": stats,
        }

    # ------------------------------------------------------------------ #
    @staticmethod
    def _new_alert_id() -> str:
        return f"ALT-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def _print_alert(result: Dict[str, Any], title: str) -> None:
    print("=" * 88)
    print(title)
    print("=" * 88)
    print(f"  告警编号 : {result['alert_id']}")
    print(f"  时间     : {result['timestamp']}")
    print(f"  来源     : {result['source']}")
    prob = result.get("probability")
    prob_text = "N/A" if prob is None else f"{prob:.6f}"
    print(f"  结论     : {'攻击' if result['is_attack'] else '正常'}"
          f"（概率 {prob_text}，阈值 {result['threshold']:.2f}）")
    print(f"  摘要     : {result['summary']}")

    if result["human_readable_reasons"]:
        print("\n  【中文归因】")
        for idx, reason in enumerate(result["human_readable_reasons"], 1):
            print(f"   {idx}. {reason}")

    if result["disposal_advice"]:
        print("\n  【处置建议】")
        for idx, advice in enumerate(result["disposal_advice"], 1):
            print(f"   {idx}. {advice}")

    if result["shap_chart_data"]:
        print("\n  【SHAP 分解】红=推向攻击 / 蓝=推向正常（log-odds 空间）")
        rows = []
        for item in result["shap_chart_data"]:
            rows.append(
                [
                    item["cn_name"],
                    f"{item['value']:.4g}",
                    f"{item['baseline_mean']:.4g}",
                    f"{item['baseline_p95']:.4g}",
                    f"{item['shap_value']:+.4f}",
                    f"{item['contribution_pct']:.1f}%",
                    "推向攻击" if item["impact"] == "attack" else "推向正常",
                ]
            )
        _print_table(["特征", "当前值", "正常均值", "95分位", "SHAP", "正向占比", "方向"], rows)

    math_info = result.get("explain_math") or {}
    if math_info:
        print("\n  【数学校验】log-odds 空间可加性（SHAP 值不是概率）")
        print(f"    expected_value          = {math_info['expected_value_logodds']}")
        if "sum_shap_logodds" in math_info:
            print(f"    sum(SHAP)               = {math_info['sum_shap_logodds']}")
            print(f"    expected + sum(SHAP)    = {math_info['log_odds_total']}")
        print(f"    sigmoid(...)            = {math_info['reconstructed_probability']}")
        if "model_probability" in math_info:
            print(f"    model.predict_proba     = {math_info['model_probability']}")
            print(f"    |差值|                  = {math_info['abs_diff']:.3e}"
                  f"  -> {'一致' if math_info['math_consistent'] else '不一致'}")
    print()


def run_self_test(threshold: float, test_path: Path) -> int:
    import pandas as pd

    print("=" * 88)
    print("阶段三自检：SHAP 归因 + 中文语义翻译引擎")
    print("=" * 88)
    explainer = DDoSExplainer(threshold=threshold)
    print(f"[加载] 模型     : {explainer.model_path}")
    print(f"[加载] 解释器   : {explainer.explainer_path}")
    print(f"[加载] 基线     : {explainer.baseline_path}"
          f" (n={explainer.baseline_meta.get('n_samples')})")
    print(f"[加载] 阈值     : {threshold}")
    print(f"[加载] 基准 log-odds = {explainer.base_value:.6f}"
          f" -> sigmoid={_sigmoid(explainer.base_value):.6f}")
    print()

    df = pd.read_parquet(test_path)
    attacks = df[df["label"] == 1]
    benign = df[df["label"] == 0]

    # 选"模型置信度最高"的攻击样本与"最像正常"的正常样本，演示信息量最大
    attack_scores = explainer.model.predict_proba(attacks[FEATURES].to_numpy(np.float64))[:, 1]
    attack_row = attacks.iloc[int(np.argmax(attack_scores))]
    benign_scores = explainer.model.predict_proba(benign[FEATURES].to_numpy(np.float64))[:, 1]
    ben_row = benign.iloc[int(np.argmin(benign_scores))]

    cases = [
        ("场景一：真实攻击流量", attack_row),
        ("场景二：真实正常流量", ben_row),
    ]
    for title, row in cases:
        payload = {name: float(row[name]) for name in FEATURES}
        result = explainer.explain_flow(payload)
        _print_alert(
            result,
            f"{title}  |  attack_type={row['attack_type']}  |  label={int(row['label'])}",
        )

    # 正常样本在默认阈值下不产生 SHAP，这里用 force_explain 展开，演示"为什么不判攻击"
    payload = {name: float(ben_row[name]) for name in FEATURES}
    forced = explainer.explain_flow(payload, force_explain=True)
    print("=" * 88)
    print("场景二补充：强制展开 SHAP（is_attack 仍为 False），验证负向贡献抑制了攻击判定")
    print("=" * 88)
    print(f"  概率={forced['probability']:.6f} | is_attack={forced['is_attack']} | "
          f"阈值={forced['threshold']:.2f}")
    for item in forced["shap_chart_data"][:6]:
        print(f"   {item['cn_name']:<14s} value={item['value']:<12.4g} "
              f"shap={item['shap_value']:+.4f} ({item['impact']})")
    info = forced["explain_math"]
    print(f"  sum(SHAP)={info['sum_shap_logodds']} + base={info['expected_value_logodds']} "
          f"-> sigmoid={info['reconstructed_probability']} "
          f"| 与模型概率差={info['abs_diff']:.3e}")
    print()

    # 规则兜底告警同构性
    rule_alert = explainer.explain_rule_alert(
        "syn_flood_zero_payload",
        {
            "src_ip": "192.0.2.45",
            "window_sec": 10,
            "zero_payload_tcp_flows": 240,
            "flow_threshold": 100,
        },
    )
    _print_alert(rule_alert, "场景三：规则兜底告警（零载荷 SYN 洪水频次窗口）")

    # 结构与一致性断言
    required = {
        "alert_id", "timestamp", "source", "is_attack", "probability",
        "threshold", "shap_chart_data", "human_readable_reasons", "disposal_advice",
    }
    for name, payload_result in (("model", forced), ("rule", rule_alert)):
        missing = required - set(payload_result)
        assert not missing, f"{name} 告警缺少字段: {missing}"
        json.dumps(payload_result, ensure_ascii=False)  # 必须可直接走 WebSocket 下发
    assert rule_alert["source"] == "rule" and rule_alert["is_attack"] is True
    assert forced["explain_math"]["math_consistent"], "SHAP 与模型概率不一致"
    assert forced["is_attack"] is False, "强制解释不应改变判定结论"

    print("=" * 88)
    print("[通过] 三个场景均输出统一 JSON 结构；SHAP 可加性与模型概率一致")
    print("=" * 88)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="阶段三: SHAP 归因 + 中文语义翻译自检",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="告警阈值")
    parser.add_argument("--test-path", default=str(DEFAULT_TEST), help="测试集 parquet")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    return run_self_test(args.threshold, Path(args.test_path))


if __name__ == "__main__":
    raise SystemExit(main())
