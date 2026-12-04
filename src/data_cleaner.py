#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段一：CIC-DDoS2019 数据清洗与 12 维纯单向特征对齐。

本模块负责把 ``data/raw/*.parquet``（dhoogla/cicddos2019 版本的 17 个 parquet
分片）清洗成阶段二可直接训练的统一样本集，并产出阶段三 SHAP 归因所需的
"正常流量基线"。

核心设计（对应论文的三条主线）
--------------------------------------------------------------------------
1. 防数据泄露的划分
   按文件名天然划分：``*-training.parquet`` -> 训练集，``*-testing.parquet``
   -> 测试集。同一次攻击战役的采样时间段不同，因此测试集是真正的"跨时段
   泛化"评估，不存在同源数据互串。

2. 12 维统一特征契约
   原始列名会先按 12 维契约映射为内部统一字段名（``flow_duration`` ...
   ``protocol``），全项目（训练 / 实时抓包 / 推理）共用同一顺序、同一单位，
   从而保证 ``live_sniffer.py`` 抓出的流可以直接喂给模型。
   列名解析对首尾空白不敏感（CIC 原始 CSV 带前导空格），同时兼容
   ``Fwd Packets Length Total`` 与 ``Total Length of Fwd Packets`` 两种写法。

3. 低误报的数据侧保障
   剔除 IP / 端口 / 时间戳等过拟合特征（本项目只用 12 维），剔除含
   inf/NaN 的脏流、非法时长流、完全重复流；再按 ``attack_type`` 分层采样
   （稀有攻击类 bootstrap 补样到 ``--min-per-class``，默认 500 条/类），
   最后做标签级均衡，避免"多数类压制少数类"导致的阈值漂移。

已知数据局限（阶段二实测确认，不是实现缺陷）
--------------------------------------------
训练集与测试集的 ``Syn`` 是两种完全不同的流形态：训练集 Syn 前向载荷约 60 字节、
带后向包；测试集 Syn（412 条）是零载荷 + ACK=1 + 无后向包 + 超长时长(60~89 s)。
训练集中"零载荷 & ACK=1 & 无回包"的样本共 365 条，**全部属于 Benign**，
攻击样本 0 条 —— 模型没有反例可学，只能把该形态判为正常，于是 Syn 检出率为 0。
实测：重加权(x10~x200)、类过采样、容量提升(leaves=127) 均只能把 Syn 检出拉到
0~6.3%，同时 FPR 翻倍。真正的修法在系统层（阶段五的零载荷 TCP 频次窗口），
而不是采样参数。

输入
----
``data/raw/*.parquet``  (17 个分片, 78 列, 含 ``Label`` 列)

输出
----
``data/processed/train_ddos.parquet``   清洗后的训练集 (12 特征 + label + attack_type)
``data/processed/test_ddos.parquet``    清洗后的测试集 (同结构)
``models/feature_baseline.json``        训练集正常流量的 mean / p95 基线

用法
----
    python src/data_cleaner.py
    python src/data_cleaner.py --raw-glob "data/raw/*.parquet" --verbose

    # 消融实验：保留重复流（论文中可用于说明"去重对误报率的影响"）
    python src/data_cleaner.py --keep-duplicates
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 路径常量：全部基于项目根目录推导，脚本可从任意工作目录运行
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_GLOB = str(PROJECT_ROOT / "data" / "raw" / "*.parquet")
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "models" / "feature_baseline.json"

# --------------------------------------------------------------------------- #
# 核心契约：12 维纯单向特征表（顺序即训练/推理的列序，禁止随意调整）
#
# 整改说明：从 12 维双向降为 12 维纯单向。所有依赖反向报文才能算出来的量
# （后向包数/字节、后向平均包长、down_up_ratio、以及双向合计的 flow_byts_s /
# flow_pkts_s）全部删除。理由是 DDoS 的攻击流量本身不维护连接状态，检测侧
# 只应依赖"看入向包就能算出来"的量；这样 Scapy 只抓入向也能 1:1 复现。
#
#   原始列名 -> 代码内部统一字段名（10 个直接映射）
# --------------------------------------------------------------------------- #
RAW_TO_INTERNAL: Dict[str, str] = {
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Fwd Packets Length Total": "totlen_fwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Mean": "fwd_pkt_len_mean",
    "Fwd Packet Length Std": "fwd_pkt_len_std",
    "SYN Flag Count": "syn_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "Protocol": "protocol",
}

# 12 维特征的固定顺序（写 parquet、训练、推理三处必须一致）
# 其中 fwd_pkts_s / fwd_byts_s 是派生量，统一按"总量 / 秒"重新计算，
# 不使用数据集里那两个可能口径不同的速率列 —— 离线与实时必须同源。
FEATURES: List[str] = [
    "flow_duration",
    "tot_fwd_pkts",
    "totlen_fwd_pkts",
    "fwd_pkt_len_max",
    "fwd_pkt_len_mean",
    "fwd_pkt_len_std",
    "fwd_pkts_s",
    "fwd_byts_s",
    "syn_flag_cnt",
    "ack_flag_cnt",
    "rst_flag_cnt",
    "protocol",
]

# 由其他列推导出来的特征（不来自原始 CSV 的直列）
DERIVED_FEATURES: Tuple[str, ...] = ("fwd_pkts_s", "fwd_byts_s")

# 兼容 CIC 官方 CSV 与部分镜像仓库的另一种列名写法
RAW_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Fwd Packets Length Total": ("Total Length of Fwd Packets",),
}

# 标签列 / 攻击类型列的内部名称
LABEL_COL = "label"
ATTACK_COL = "attack_type"

# 特征的中文名与单位：写入 baseline JSON，供阶段三"自然语言翻译引擎"复用
FEATURE_META: Dict[str, Tuple[str, str]] = {
    "flow_duration": ("流持续时间", "us"),
    "tot_fwd_pkts": ("前向包总数", "packets"),
    "totlen_fwd_pkts": ("前向总载荷字节数", "bytes"),
    "fwd_pkt_len_max": ("前向最大包长", "bytes"),
    "fwd_pkt_len_mean": ("前向平均包长", "bytes"),
    "fwd_pkt_len_std": ("前向包长标准差", "bytes"),
    "fwd_pkts_s": ("前向包速率", "packets/s"),
    "fwd_byts_s": ("前向字节速率", "bytes/s"),
    "syn_flag_cnt": ("SYN 标志位计数", "count"),
    "ack_flag_cnt": ("ACK 标志位计数", "count"),
    "rst_flag_cnt": ("RST 标志位计数", "count"),
    "protocol": ("协议号", "code"),
}

assert len(FEATURES) == 12, "12 维纯单向契约被破坏"
assert set(FEATURE_META) == set(FEATURES), "特征元数据必须覆盖 12 维契约"

BENIGN_TOKEN = "benign"
UNKNOWN_ATTACK = "UNKNOWN"

log = logging.getLogger("data_cleaner")


class ColumnContractError(RuntimeError):
    """原始数据不满足 12 维契约时抛出，避免带着错列继续训练。"""


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def force_utf8_stdio() -> None:
    """把标准输出切到 UTF-8。

    Windows 控制台默认 cp936，中文日志在 pwsh / VS Code 终端里会变成乱码，
    这里显式重编码；若终端不支持则静默跳过，不影响清洗逻辑。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def configure_logging(verbose: bool = False) -> None:
    """统一日志格式：不带时间戳，便于把输出直接贴进毕业论文附录。"""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stdout,
        force=True,
    )


def human_int(value: int) -> str:
    return f"{value:,}"


def human_float(value: float, digits: int = 2) -> str:
    if not np.isfinite(value):
        return str(value)
    return f"{value:,.{digits}f}"


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} GB"


# --------------------------------------------------------------------------- #
# 1. 按文件名划分训练集 / 测试集
# --------------------------------------------------------------------------- #
def split_files_by_name(files: Sequence[str]) -> Tuple[List[Path], List[Path], List[Path]]:
    """把文件名里带 ``-training`` / ``-testing`` 的分片分到两个集合。

    返回 ``(train_files, test_files, ignored_files)``，其中 ignored 为无法判定的
    文件（避免静默丢数据，主流程会打印警告）。
    """
    train_files: List[Path] = []
    test_files: List[Path] = []
    ignored: List[Path] = []

    for raw_path in files:
        path = Path(raw_path)
        name = path.name.lower()
        if "-training." in name:
            train_files.append(path)
        elif "-testing." in name:
            test_files.append(path)
        else:
            ignored.append(path)

    return sorted(train_files), sorted(test_files), sorted(ignored)


# --------------------------------------------------------------------------- #
# 2. 列名解析（容忍前导空格与官方别名）
# --------------------------------------------------------------------------- #
def resolve_columns(available: Iterable[str]) -> Dict[str, str]:
    """把 12 维契约里声明的原始列名解析到文件中的真实列名。

    匹配顺序：精确匹配 -> 去首尾空格后不区分大小写匹配 -> 官方别名匹配。
    缺列时抛出 :class:`ColumnContractError` 并列出缺失项，绝不静默补 0。
    """
    available_list = [str(c) for c in available]
    stripped_index: Dict[str, str] = {}
    for name in available_list:
        stripped_index.setdefault(name.strip().lower(), name)

    resolved: Dict[str, str] = {}
    missing: List[str] = []

    for raw_name in RAW_TO_INTERNAL:
        candidates = (raw_name, *RAW_ALIASES.get(raw_name, ()))
        found: str | None = None
        for candidate in candidates:
            if candidate in available_list:
                found = candidate
                break
            key = candidate.strip().lower()
            if key in stripped_index:
                found = stripped_index[key]
                break
        if found is None:
            missing.append(raw_name)
        else:
            resolved[raw_name] = found

    if missing:
        preview = ", ".join(repr(c) for c in available_list[:24])
        raise ColumnContractError(
            "原始数据缺少 12 维契约中的列: " + ", ".join(repr(m) for m in missing)
            + "\n该文件实际列名(前 24 个): " + preview
        )
    return resolved


def find_label_column(columns: Iterable[str]) -> str:
    """定位标签列（兼容 ``Label`` / `` Label`` / ``label``）。"""
    for name in columns:
        if str(name).strip().lower() == "label":
            return str(name)
    raise ColumnContractError("原始数据中未找到标签列 'Label'")


# --------------------------------------------------------------------------- #
# 3. 读取单个分片：列映射 + 标签二值化
# --------------------------------------------------------------------------- #
def read_one(path: Path) -> pd.DataFrame:
    """读取单个 parquet 分片，输出只含 12 特征 + attack_type + label 的窄表。

    只读取需要的列（而非 78 列），17 个分片全量清洗时的内存占用约为原来的 1/4。
    """
    wanted = [*RAW_TO_INTERNAL.keys(), "Label"]
    try:
        raw_df = pd.read_parquet(path, columns=wanted)
        colmap = {name: name for name in RAW_TO_INTERNAL}
        label_col = "Label"
    except Exception:
        # 列名带空白/别名时退化为全列读取，再按契约解析（代价仅出现在异常分片上）
        raw_df = pd.read_parquet(path)
        colmap = resolve_columns(raw_df.columns)
        label_col = find_label_column(raw_df.columns)

    out = pd.DataFrame(
        {internal: raw_df[colmap[raw]].to_numpy() for raw, internal in RAW_TO_INTERNAL.items()}
    )

    # ---- 派生特征：统一按 "总量 / 秒" 重新计算 ----
    # 不用数据集自带的 Flow Bytes/s、Flow Packets/s，因为那是双向合计口径，
    # 且不同来源的实现细节不一致。这里只用前向的量除以时长，实时抓包照抄同一公式。
    duration_s = out["flow_duration"].astype("float64") / 1e6
    safe_duration = duration_s.where(duration_s > 0)
    out["fwd_pkts_s"] = (out["tot_fwd_pkts"] / safe_duration).fillna(0.0).astype("float64")
    out["fwd_byts_s"] = (out["totlen_fwd_pkts"] / safe_duration).fillna(0.0).astype("float64")
    out = out[FEATURES]

    # ---- 标签：'Benign'(不区分大小写) -> 0，其余攻击类型 -> 1 ----
    labels = raw_df[label_col].astype("string").str.strip()
    labels_filled = labels.fillna("")
    is_missing = labels_filled.eq("")
    is_benign = labels_filled.str.lower().eq(BENIGN_TOKEN)

    label = np.where(is_benign.to_numpy(), 0, 1).astype("int8")
    label[is_missing.to_numpy()] = -1  # -1 表示标签缺失，清洗阶段整行丢弃

    out[ATTACK_COL] = labels_filled.where(~is_missing, UNKNOWN_ATTACK).astype("string")
    out[LABEL_COL] = label
    return out


def load_split(paths: Sequence[Path], split_name: str) -> pd.DataFrame:
    """读取并合并一个 split 下的所有分片。"""
    frames: List[pd.DataFrame] = []
    for path in paths:
        frame = read_one(path)
        log.info(
            "    读取 %-26s %s 行", path.name, human_int(len(frame))
        )
        frames.append(frame)

    merged = pd.concat(frames, ignore_index=True)
    log.info(
        "  [%s] 合并完成: %s 行, 列数=%d",
        split_name,
        human_int(len(merged)),
        len(FEATURES) + 2,
    )
    return merged


# --------------------------------------------------------------------------- #
# 4. 脏数据清洗
# --------------------------------------------------------------------------- #
def clean_frame(
    df: pd.DataFrame, split_name: str, drop_duplicates: bool = True
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """执行契约规定的四步清洗，返回 ``(clean_df, stats)``。

    步骤：
      1) 丢弃标签缺失的行（label = -1）
      2) 12 维特征强制数值化，``±inf`` 替换为 ``NaN`` 后删含缺失值的行
      3) 删除 ``flow_duration <= 0`` 的异常流
      4) 去重（完全相同的特征 + 标签才算重复）
    """
    stats: Dict[str, int] = {"input_rows": len(df)}

    # ---- 1) 标签缺失 ----
    missing_label = int((df[LABEL_COL] < 0).sum())
    if missing_label:
        df = df[df[LABEL_COL] >= 0]
    stats["dropped_missing_label"] = missing_label

    # ---- 2) 数值化 + inf/NaN ----
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[FEATURES] = df[FEATURES].astype("float64")

    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    non_finite = int(df[FEATURES].isna().any(axis=1).sum())
    if non_finite:
        df = df.dropna(subset=FEATURES)
    stats["dropped_nonfinite_nan"] = non_finite

    # ---- 3) 非法时长 ----
    invalid_duration = int((df["flow_duration"] <= 0).sum())
    if invalid_duration:
        df = df[df["flow_duration"] > 0]
    stats["dropped_invalid_duration"] = invalid_duration

    # ---- 4) 去重 ----
    stats["dropped_duplicates"] = 0
    if drop_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        stats["dropped_duplicates"] = before - len(df)

    df = df.reset_index(drop=True)
    stats["output_rows"] = len(df)

    log.info("  [清洗] %s", split_name)
    log.info("    - 标签缺失丢弃       : %s 行", human_int(stats["dropped_missing_label"]))
    log.info("    - inf/NaN 丢弃       : %s 行", human_int(stats["dropped_nonfinite_nan"]))
    log.info("    - flow_duration<=0   : %s 行", human_int(stats["dropped_invalid_duration"]))
    log.info("    - 完全重复流丢弃     : %s 行", human_int(stats["dropped_duplicates"]))
    log.info(
        "    - 清洗前后           : %s -> %s 行 (保留 %.2f%%)",
        human_int(stats["input_rows"]),
        human_int(stats["output_rows"]),
        100.0 * stats["output_rows"] / max(stats["input_rows"], 1),
    )
    return df, stats


# --------------------------------------------------------------------------- #
# 5. 分布报告与类别均衡
# --------------------------------------------------------------------------- #
def report_distribution(df: pd.DataFrame, title: str) -> None:
    """打印 label=0 / label=1 数量以及攻击细分类型分布。"""
    total = len(df)
    n_benign = int((df[LABEL_COL] == 0).sum())
    n_attack = int((df[LABEL_COL] == 1).sum())

    log.info("  [分布] %s | 样本=%s | 正常(label=0)=%s | 攻击(label=1)=%s",
             title, human_int(total), human_int(n_benign), human_int(n_attack))

    if total:
        log.info(
            "    正常占比 %.2f%% | 攻击占比 %.2f%%",
            100.0 * n_benign / total,
            100.0 * n_attack / total,
        )

    counts = df[ATTACK_COL].value_counts(dropna=False)
    log.info("    攻击细分类型分布 (共 %d 类):", len(counts))
    width = max((len(str(idx)) for idx in counts.index), default=8)
    for attack_type, count in counts.items():
        share = 100.0 * int(count) / max(total, 1)
        log.info(
            "      - %-*s : %10s  (%6.2f%%)",
            width,
            str(attack_type),
            human_int(int(count)),
            share,
        )


def upsample_rare_attack_classes(
    df: pd.DataFrame, min_per_class: int, seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, Tuple[int, int]]]:
    """对样本量不足的攻击类做 bootstrap 过采样，使其达到 ``min_per_class``。

    动机：训练集里 UDPLag 仅 38 条、NetBIOS 175 条、LDAP 305 条。单类样本过少
    时，模型几乎无法为该攻击形态建立决策边界。

    实现细节：
      * 只复制真实样本（bootstrap），不做 SMOTE 插值，避免在 12 维里造出不存在的
        流量形态（``flow_byts_s`` / ``totlen_*`` 之间有强耦合关系，线性插值会产生
        物理上不可能的样本）。
      * 正常流量（label=0）不动，因此 ``feature_baseline.json`` 不受影响。
      * 过采样发生在去重之后，重复行是有意为之（记录在返回的 stats 里）。

    返回 ``(df, {attack_type: (before, after)})``。
    """
    if min_per_class <= 0:
        return df, {}

    rng = np.random.default_rng(seed)
    parts: List[pd.DataFrame] = [df[df[LABEL_COL] == 0]]
    stats: Dict[str, Tuple[int, int]] = {}

    for attack_type, group in df[df[LABEL_COL] == 1].groupby(ATTACK_COL, observed=True):
        before = len(group)
        if before >= min_per_class:
            parts.append(group)
            stats[str(attack_type)] = (before, before)
            continue
        extra_idx = rng.choice(before, size=min_per_class - before, replace=True)
        parts.append(pd.concat([group, group.iloc[extra_idx]], ignore_index=True))
        stats[str(attack_type)] = (before, min_per_class)

    merged = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return merged, stats


def cap_attack_classes(
    df: pd.DataFrame, max_per_class: int, seed: int = 42
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """对样本量过大的攻击类做上限截断（按 ``attack_type`` 分层随机抽取）。

    实验结论（阶段二复核）：把 Syn 从 41,619 截断到 20,000 后，整体 F1 从 0.9729
    降到 0.9610、FPR 从 0.0017 升到 0.0022，而 Syn 类检出率仍然是 0.0000。
    也就是说"削多数类"既没有解决少数类学习问题，又削弱了整体决策边界，因此默认
    ``max_per_class=0`` 表示不启用。该开关保留给论文做采样策略消融实验。
    """
    if max_per_class <= 0:
        return df, {}

    parts: List[pd.DataFrame] = [df[df[LABEL_COL] == 0]]
    capped: Dict[str, int] = {}
    for attack_type, group in df[df[LABEL_COL] == 1].groupby(ATTACK_COL, observed=True):
        if len(group) > max_per_class:
            parts.append(group.sample(n=max_per_class, random_state=seed))
            capped[str(attack_type)] = len(group)
        else:
            parts.append(group)

    merged = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return merged, capped


def balance_train(
    df: pd.DataFrame,
    max_ratio: float = 2.0,
    target_ratio: float = 1.5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """训练集类别均衡：仅当多数类/少数类 > ``max_ratio`` 时做分层随机欠采样。

    - 测试集永不改动，保留真实分布，否则评估指标会失真。
    - 欠采样按 ``attack_type`` 分层，保证每一类攻击都被保留（避免某一类攻击被
      整体抽没，导致模型对该类攻击完全失明）。
    - 目标比例控制在 ``1 : target_ratio`` 以内。
    """
    n0 = int((df[LABEL_COL] == 0).sum())
    n1 = int((df[LABEL_COL] == 1).sum())
    info: Dict[str, object] = {
        "before": {0: n0, 1: n1},
        "after": {0: n0, 1: n1},
        "ratio_before": None,
        "ratio_after": None,
        "applied": False,
    }

    if n0 == 0 or n1 == 0:
        log.info("  [平衡] %s 中某一类为 0，跳过欠采样（请检查数据完整性）", "训练集")
        return df, info

    ratio_before = max(n0, n1) / min(n0, n1)
    info["ratio_before"] = ratio_before
    log.info(
        "  [平衡] 训练集 label=1 : label=0 = %.3f : 1 (阈值 %.2f)",
        ratio_before,
        max_ratio,
    )

    if ratio_before <= max_ratio:
        info["ratio_after"] = ratio_before
        log.info(
            "    未超过阈值 %.2f (多数类/少数类)，保持原始分布，不做欠采样",
            max_ratio,
        )
        return df, info

    majority_label = 1 if n1 > n0 else 0
    minority_n = min(n0, n1)
    target_majority = int(round(minority_n * target_ratio))

    majority_df = df[df[LABEL_COL] == majority_label]
    minority_df = df[df[LABEL_COL] != majority_label]

    frac = target_majority / max(len(majority_df), 1)
    sampled_parts: List[pd.DataFrame] = []
    for attack_type, group in majority_df.groupby(ATTACK_COL, observed=True):
        take = int(round(len(group) * frac))
        take = max(1, min(take, len(group)))  # 每类至少留 1 条
        sampled_parts.append(group.sample(n=take, random_state=seed))
    sampled_majority = pd.concat(sampled_parts, ignore_index=True)

    # 小类保底可能让总行数略超目标，再做一次等概率裁剪
    if len(sampled_majority) > target_majority:
        sampled_majority = sampled_majority.sample(n=target_majority, random_state=seed)

    balanced = (
        pd.concat([minority_df, sampled_majority], ignore_index=True)
        .sample(frac=1.0, random_state=seed)  # 打乱，避免同源攻击连续出现
        .reset_index(drop=True)
    )

    b0 = int((balanced[LABEL_COL] == 0).sum())
    b1 = int((balanced[LABEL_COL] == 1).sum())
    info.update(
        {
            "applied": True,
            "after": {0: b0, 1: b1},
            "ratio_after": max(b0, b1) / max(min(b0, b1), 1),
            "majority_class": majority_label,
            "sampled_from": len(majority_df),
            "sampled_to": len(sampled_majority),
        }
    )
    log.info(
        "    已对 label=%d 分层欠采样: %s -> %s 行, 新的比例 %.3f : 1",
        majority_label,
        human_int(len(majority_df)),
        human_int(len(sampled_majority)),
        float(info["ratio_after"]),
    )
    return balanced, info


# --------------------------------------------------------------------------- #
# 6. 正常流量基线（供阶段三 SHAP 对比解释）
# --------------------------------------------------------------------------- #
def build_baseline(train_df: pd.DataFrame) -> Dict[str, object]:
    """计算训练集正常流量（label=0）在 12 维上的均值与 95 分位数。"""
    benign = train_df[train_df[LABEL_COL] == 0]
    if benign.empty:
        raise ValueError("训练集中没有 label=0 的正常流量，无法构建基线")

    baseline: Dict[str, Dict[str, object]] = {}
    for col in FEATURES:
        series = benign[col]
        cn_name, unit = FEATURE_META[col]
        baseline[col] = {
            "display_name": cn_name,
            "unit": unit,
            "mean": float(series.mean()),
            "median": float(series.median()),
            "p95": float(series.quantile(0.95)),
            "p99": float(series.quantile(0.99)),
            "max": float(series.max()),
        }

    return {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": "CIC-DDoS2019 (dhoogla/cicddos2019 parquet)",
            "split": "train",
            "filter": "label == 0 (Benign)",
            "n_samples": int(len(benign)),
            "quantile": 0.95,
            "note": (
                "以正常流量为参照: 阶段三用 mean/p95 描述偏离倍数, 用 median 兜底。"
                "flow_byts_s / totlen_bwd_pkts 等特征为强重尾分布(mean 被极端值抬高), "
                "对比解释时优先用 median 与 p95, mean 仅作参考。"
            ),
        },
        "feature_order": FEATURES,
        "baseline": baseline,
    }


def print_baseline_table(baseline: Dict[str, object]) -> None:
    """把基线打印成论文可用的表格。"""
    stats = baseline["baseline"]  # type: ignore[index]
    meta = baseline["meta"]  # type: ignore[index]
    log.info("  [基线] 训练集正常流量 (label=0) 样本数: %s", human_int(int(meta["n_samples"])))
    log.info("    %-18s %14s %14s %14s %14s", "feature", "mean", "median", "p95", "max")
    log.info("    %s", "-" * 78)
    for col in FEATURES:
        item = stats[col]
        log.info(
            "    %-18s %14s %14s %14s %14s",
            col,
            human_float(float(item["mean"])),
            human_float(float(item["median"])),
            human_float(float(item["p95"])),
            human_float(float(item["max"])),
        )


# --------------------------------------------------------------------------- #
# 7. 落盘
# --------------------------------------------------------------------------- #
def save_split(df: pd.DataFrame, path: Path) -> int:
    """按固定列序写 parquet：12 维特征 -> label -> attack_type。"""
    out = df[FEATURES + [LABEL_COL, ATTACK_COL]].copy()
    out[LABEL_COL] = out[LABEL_COL].astype("int8")
    out[ATTACK_COL] = out[ATTACK_COL].astype("string")
    out = out.reset_index(drop=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False, engine="pyarrow")
    size = path.stat().st_size
    log.info("  [输出] %s  (%s 行, %s)", path, human_int(len(out)), human_size(size))
    return size


def save_baseline(baseline: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(baseline, fp, ensure_ascii=False, indent=2)
    log.info("  [输出] %s  (%s)", path, human_size(path.stat().st_size))


# --------------------------------------------------------------------------- #
# 8. 主流程
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="阶段一: CIC-DDoS2019 数据清洗 + 12 维特征对齐 + 正常流量基线",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-glob", default=DEFAULT_RAW_GLOB, help="原始 parquet 通配路径")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="清洗结果输出目录")
    parser.add_argument(
        "--baseline-path", default=str(DEFAULT_BASELINE_PATH), help="正常流量基线 JSON 路径"
    )
    parser.add_argument(
        "--max-imbalance-ratio",
        type=float,
        default=2.0,
        help="触发欠采样的类别比例阈值（多数类/少数类）",
    )
    parser.add_argument(
        "--target-ratio", type=float, default=1.5, help="欠采样后的目标比例上限"
    )
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=500,
        help="每种攻击类型的最少样本数，不足则 bootstrap 过采样（0=关闭）",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="每种攻击类型的最大样本数，0=不截断（实验证明截断会降低整体 F1）",
    )
    parser.add_argument("--seed", type=int, default=42, help="欠采样与打乱的随机种子")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="保留重复流（仅用于论文消融实验，默认去重）",
    )
    parser.add_argument("--verbose", action="store_true", help="输出调试日志")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    force_utf8_stdio()
    args = parse_args(argv)
    configure_logging(args.verbose)
    started = time.perf_counter()

    log.info("=" * 78)
    log.info("阶段一：数据清洗与 12 维纯单向特征对齐")
    log.info("项目根目录: %s", PROJECT_ROOT)
    log.info("=" * 78)

    if len(FEATURES) != 12:
        raise AssertionError(f"12 维特征契约被破坏: FEATURES 长度为 {len(FEATURES)}")

    # ---------------- 1) 发现分片并按文件名划分 ----------------
    files = sorted(glob.glob(args.raw_glob))
    if not files:
        log.error("未匹配到任何 parquet 文件: %s", args.raw_glob)
        log.error("请把 CIC-DDoS2019 的 CSV 或 parquet 放到 data/raw/ 下再运行。")
        return 2

    train_files, test_files, ignored = split_files_by_name(files)
    log.info("[划分] 匹配到 %d 个文件 | 训练集 %d 个 | 测试集 %d 个",
             len(files), len(train_files), len(test_files))
    log.info("  训练集: %s", ", ".join(p.name for p in train_files) or "(空)")
    log.info("  测试集: %s", ", ".join(p.name for p in test_files) or "(空)")
    if ignored:
        log.warning(
            "  已忽略 %d 个文件名不含 -training/-testing 的分片: %s",
            len(ignored),
            ", ".join(p.name for p in ignored),
        )
    if not train_files or not test_files:
        log.error("训练集或测试集为空，无法继续（请检查文件名是否包含 -training/-testing）。")
        return 2

    # ---------------- 2) 列映射契约 ----------------
    log.info("-" * 78)
    log.info("[契约] 12 维特征列名映射（原始列名 -> 内部统一字段名）")
    for idx, (raw_name, internal) in enumerate(RAW_TO_INTERNAL.items(), start=1):
        log.info("  %2d. %-32s -> %-18s [%s / %s]",
                 idx, raw_name, internal, *FEATURE_META[internal])
    for name in DERIVED_FEATURES:
        cn_name, unit = FEATURE_META[name]
        log.info("  派生. %-32s -> %-18s [%s / %s]", "总量 ÷ 时长(秒)", name, cn_name, unit)
    log.info("-" * 78)

    # ---------------- 3) 读取 ----------------
    log.info("[读取] 训练集分片:")
    train_raw = load_split(train_files, "训练集")
    log.info("[读取] 测试集分片:")
    test_raw = load_split(test_files, "测试集")

    # ---------------- 4) 清洗 ----------------
    log.info("-" * 78)
    train_df, _ = clean_frame(train_raw, "训练集", drop_duplicates=not args.keep_duplicates)
    test_df, _ = clean_frame(test_raw, "测试集", drop_duplicates=not args.keep_duplicates)
    del train_raw, test_raw

    # ---------------- 5) 分布与采样 ----------------
    log.info("-" * 78)
    report_distribution(train_df, "训练集(清洗后)")

    # 5.1 按 attack_type 分层：先削上限（默认关闭），再补下限（默认 500 条/类）
    train_df, capped = cap_attack_classes(train_df, args.max_per_class, args.seed)
    train_df, upsampled = upsample_rare_attack_classes(train_df, args.min_per_class, args.seed)
    log.info(
        "  [采样] 按 attack_type 分层: max_per_class=%s | min_per_class=%s",
        args.max_per_class or "不截断",
        args.min_per_class or "不补样",
    )
    if capped:
        for attack_type, before in capped.items():
            log.info("    - 截断 %-10s %s -> %s", attack_type, human_int(before),
                     human_int(args.max_per_class))
    for attack_type, (before, after) in upsampled.items():
        if after != before:
            log.info("    - 补样 %-10s %s -> %s", attack_type, human_int(before), human_int(after))
    if not capped and all(a == b for b, a in upsampled.values()):
        log.info("    - 无需调整（所有攻击类样本量均已达到下限）")

    # 5.2 标签级均衡（仅在多数类/少数类 > max_ratio 时触发）
    log.info("-" * 78)
    train_df, balance_info = balance_train(
        train_df,
        max_ratio=args.max_imbalance_ratio,
        target_ratio=args.target_ratio,
        seed=args.seed,
    )
    log.info("-" * 78)
    report_distribution(train_df, "训练集(采样后, 用于训练)")
    log.info("-" * 78)
    # 测试集只报告，永不重采样
    report_distribution(test_df, "测试集(跨时段, 保持真实分布)")

    # ---------------- 6) 正常流量基线 ----------------
    log.info("-" * 78)
    baseline = build_baseline(train_df)
    print_baseline_table(baseline)

    # ---------------- 7) 落盘 ----------------
    log.info("-" * 78)
    out_dir = Path(args.out_dir)
    save_split(train_df, out_dir / "train_ddos.parquet")
    save_split(test_df, out_dir / "test_ddos.parquet")
    save_baseline(baseline, Path(args.baseline_path))

    # ---------------- 8) 汇总 ----------------
    log.info("=" * 78)
    log.info(
        "[汇总] 训练集 %s 行 (正常 %s / 攻击 %s) | 测试集 %s 行 (正常 %s / 攻击 %s)",
        human_int(len(train_df)),
        human_int(int((train_df[LABEL_COL] == 0).sum())),
        human_int(int((train_df[LABEL_COL] == 1).sum())),
        human_int(len(test_df)),
        human_int(int((test_df[LABEL_COL] == 0).sum())),
        human_int(int((test_df[LABEL_COL] == 1).sum())),
    )
    log.info(
        "[汇总] 训练集攻击类型 %d 类 | 测试集攻击类型 %d 类 | 欠采样=%s",
        train_df[ATTACK_COL].nunique(),
        test_df[ATTACK_COL].nunique(),
        "是" if balance_info.get("applied") else "否",
    )
    unseen = sorted(set(test_df[ATTACK_COL].unique()) - set(train_df[ATTACK_COL].unique()))
    if unseen:
        log.info("[汇总] 仅出现在测试集的攻击类型(真正的未知攻击): %s", ", ".join(map(str, unseen)))
    log.info("[完成] 总耗时 %.2f s", time.perf_counter() - started)
    log.info("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
