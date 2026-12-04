#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段二：多模型对比训练、低误报阈值调优与全局可解释性。

本阶段在阶段一产出的干净样本上完成四件事：

1. **多模型对比实验**（论文第 3 章）
   Decision Tree（基线）/ Random Forest / MLP（Pipeline + StandardScaler）/
   LightGBM（主模型，``class_weight={0: 2.0, 1: 1.0}`` 加重正常流量的误报代价）。

2. **六项指标的 Markdown 对比表**
   Accuracy / Precision / Recall / F1 / FPR / 单条样本平均推理耗时(ms)。

3. **低误报阈值调优**
   对 LightGBM 的概率输出遍历 [0.5, 0.7, 0.8, 0.85, 0.9, 0.95]，量化高阈值
   如何把 FPR 压下去、代价是多少 Recall —— 这是"阈值 0.95"这条设计决策的
   实验依据。

4. **全局可解释性**
   ``shap.TreeExplainer`` + 2000 条随机测试样本 -> SHAP Summary（蜂群）图。

产物
----
``models/lgbm_ddos.pkl``           训练好的 LightGBM
``models/shap_explainer.pkl``      预构建的 TreeExplainer
``data/processed/confusion_matrix.png``  LightGBM 混淆矩阵（0.50 / 0.95 双阈值）
``data/processed/shap_summary.png``      全局特征贡献蜂群图

用法
----
    python src/train_model.py
    python src/train_model.py --shap-sample 1000 --seed 2024

注意
----
* 特征严格取自 ``data_cleaner.FEATURES``（12 维单一真源），``attack_type``
  只用于展示，绝不进入模型。
* 测试集是跨时段 / 跨攻击类型的独立战役数据，指标会明显低于训练集 CV 分数，
  这是真实泛化能力的体现，不是实现缺陷。
"""

from __future__ import annotations

import argparse
import sys
import time
import unicodedata
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")  # 无 GUI 环境（服务器 / CI）必须放在 pyplot 之前

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from matplotlib import font_manager
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# shap 0.4x~0.5x 对 LightGBM 二分类的 shap_values 返回形态变过，会刷一条 UserWarning。
# 本模块三种形态都做了兼容，警告无信息量，直接静音，避免污染终端/CI 日志。
warnings.filterwarnings("ignore", message=".*shap values output has changed.*")
warnings.filterwarnings("ignore", category=UserWarning, module="shap.*")

# 12 维特征契约的单一真源：从阶段一模块导入，杜绝列名/列序漂移
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_cleaner import ATTACK_COL, FEATURES, LABEL_COL  # noqa: E402

# --------------------------------------------------------------------------- #
# 默认路径与实验参数
# --------------------------------------------------------------------------- #
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "processed" / "train_ddos.parquet"
DEFAULT_TEST = PROJECT_ROOT / "data" / "processed" / "test_ddos.parquet"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "lgbm_ddos.pkl"
DEFAULT_EXPLAINER = PROJECT_ROOT / "models" / "shap_explainer.pkl"
DEFAULT_CM_PNG = PROJECT_ROOT / "data" / "processed" / "confusion_matrix.png"
DEFAULT_SHAP_PNG = PROJECT_ROOT / "data" / "processed" / "shap_summary.png"

THRESHOLD_GRID: Tuple[float, ...] = (0.5, 0.7, 0.8, 0.85, 0.9, 0.95)
DEPLOY_THRESHOLD = 0.95  # 系统级低误报阈值（与阶段五的在线判定保持一致）

# LightGBM 主模型超参：偏保守的容量 + 强正则，避免在 12 维上过拟合到噪声
LGBM_PARAMS = dict(
    objective="binary",
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    reg_alpha=0.0,
    class_weight={0: 2.0, 1: 1.0},  # 关键: 误报(false positive)的代价是漏报的 2 倍
    n_jobs=-1,
    random_state=42,
    verbose=-1,
)


# --------------------------------------------------------------------------- #
# 终端输出工具
# --------------------------------------------------------------------------- #
def force_utf8_stdio() -> None:
    """Windows 控制台 cp936 -> UTF-8，避免中文表格乱码。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def _display_width(text: str) -> int:
    """终端显示宽度：中文/全角按 2 列计算，保证 Markdown 表格在终端里对齐。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def print_md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """打印规整的 Markdown 表格（可直接粘进论文或 README）。"""
    cells = [[str(cell) for cell in row] for row in rows]
    widths: List[int] = []
    for idx, head in enumerate(headers):
        width = _display_width(str(head))
        for row in cells:
            width = max(width, _display_width(row[idx]))
        widths.append(width)

    def pad(text: str, width: int) -> str:
        return text + " " * (width - _display_width(text))

    lines = [
        "| " + " | ".join(pad(str(h), w) for h, w in zip(headers, widths)) + " |",
        "|" + "|".join("-" * (w + 2) for w in widths) + "|",
    ]
    for row in cells:
        lines.append("| " + " | ".join(pad(c, w) for c, w in zip(row, widths)) + " |")
    print("\n".join(lines))


def _feature_cn(name: str) -> str:
    """特征中文名（从阶段一模块的元数据取，保持单一真源）。"""
    from data_cleaner import FEATURE_META

    return FEATURE_META.get(name, ("", ""))[0]


def hr(title: str = "") -> None:
    print("\n" + "=" * 88)
    if title:
        print(title)
        print("=" * 88)


# --------------------------------------------------------------------------- #
# 中文字体与绘图
# --------------------------------------------------------------------------- #
CJK_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "DengXian",
    "SimSun",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
)


def setup_matplotlib() -> Optional[str]:
    """配置 matplotlib 并在可用时启用中文字体，返回字体名（不可用返回 None）。"""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlesize": 12,
            "figure.autolayout": False,
        }
    )
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            return name
    return None


def plot_confusion_matrices(
    y_true: np.ndarray,
    proba: np.ndarray,
    path: Path,
    cjk_font: Optional[str],
    thresholds: Sequence[float] = (0.5, DEPLOY_THRESHOLD),
) -> None:
    """把多个阈值下的混淆矩阵并排画在一张图上（论文只需一张图）。"""
    zh = cjk_font is not None
    labels = ["正常流量 (0)", "攻击流量 (1)"] if zh else ["Benign (0)", "Attack (1)"]
    axis_x = "预测标签" if zh else "Predicted label"
    axis_y = "真实标签" if zh else "True label"
    main_title = (
        "LightGBM 混淆矩阵（跨时段测试集）" if zh else "LightGBM Confusion Matrix (cross-period test set)"
    )

    fig, axes = plt.subplots(1, len(thresholds), figsize=(5.0 * len(thresholds), 4.4))
    if len(thresholds) == 1:
        axes = np.array([axes])

    for ax, thr in zip(axes, thresholds):
        pred = (proba >= thr).astype(np.int8)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        image = ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel(axis_x)
        ax.set_ylabel(axis_y)
        sub_title = f"阈值 = {thr:.2f}" if zh else f"threshold = {thr:.2f}"
        ax.set_title(f"{sub_title}\nRecall={recall:.4f}  FPR={fpr:.4f}", fontsize=11)

        threshold_color = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color="white" if cm[i, j] > threshold_color else "#1f2430",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(main_title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 数据与模型
# --------------------------------------------------------------------------- #
def load_split(path: Path, name: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """读取样本集，返回 (X, y, 原始 DataFrame)。

    ``attack_type`` 只保留在 DataFrame 里用于报告，绝不进入 X。
    """
    if not path.exists():
        raise FileNotFoundError(f"{name}不存在: {path}（请先执行阶段一 data_cleaner.py）")

    df = pd.read_parquet(path)
    missing = [c for c in FEATURES + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}缺少必要列: {missing}")

    X = df[FEATURES].to_numpy(dtype=np.float64, copy=True)
    y = df[LABEL_COL].to_numpy(dtype=np.int8, copy=True)

    if not np.isfinite(X).all():
        raise ValueError(f"{name}的 12 维特征中存在 NaN/inf，请重新执行阶段一清洗")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError(f"{name}的标签列出现非 0/1 值: {np.unique(y)}")

    print(
        f"[数据] {name}: {len(df):,} 行 x {len(FEATURES)} 维 | "
        f"正常(0)={int((y == 0).sum()):,} | 攻击(1)={int((y == 1).sum()):,}"
    )
    return X, y, df


def build_models(seed: int) -> Dict[str, object]:
    """构建四个对比模型（每次调用都返回全新实例，避免状态污染）。"""
    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=5, random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed
        ),
        # 神经网络对量纲极敏感: 12 维里 fwd_byts_s 可达 1e9 而 flag 只有 0/1,
        # 必须 Pipeline + StandardScaler, 否则梯度爆炸/不收敛。
        "MLP": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        batch_size=256,
                        learning_rate_init=1e-3,
                        max_iter=200,
                        early_stopping=True,
                        n_iter_no_change=10,
                        validation_fraction=0.1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "LightGBM": LGBMClassifier(**{**LGBM_PARAMS, "random_state": seed}),
    }


def measure_latency_ms(model, X: np.ndarray, repeats: int = 3) -> float:
    """单条样本平均推理耗时(ms)。

    做法：先用 1000 条样本 warm-up（排除首调用编译/缓存开销），再对完整测试集
    重复 ``repeats`` 次取最快一次，除以样本数。取最小值而非均值，是为了剔除
    操作系统调度抖动带来的噪声。
    """
    warm = X[: min(1000, len(X))]
    model.predict(warm)

    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(X)
        best = min(best, time.perf_counter() - start)
    return best * 1000.0 / len(X)


def evaluate(model, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """在给定阈值下计算六项指标。"""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# --------------------------------------------------------------------------- #
# 阈值调优
# --------------------------------------------------------------------------- #
def threshold_sweep(
    proba: np.ndarray, y: np.ndarray, grid: Sequence[float]
) -> List[Dict[str, float]]:
    """遍历阈值，输出 Recall / Precision / FPR 等指标。"""
    rows: List[Dict[str, float]] = []
    for thr in grid:
        pred = (proba >= thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
                "flagged": int(tp + fp),
                "fp": int(fp),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# SHAP 全局解释
# --------------------------------------------------------------------------- #
def build_explainer(model) -> shap.TreeExplainer:
    """构建 TreeExplainer。

    直接传 sklearn 包装器（LGBMClassifier）即可，shap 会内部取 ``booster_``；
    保存到磁盘后阶段三可直接复用，无需重复解析模型树结构。
    """
    return shap.TreeExplainer(model)


def shap_values_for_attack_class(
    explainer: shap.TreeExplainer, X_sample: np.ndarray
) -> np.ndarray:
    """兼容 LightGBM 二分类 SHAP 的三种输出形态，返回 (n_samples, 16)。"""
    raw = explainer.shap_values(X_sample)

    if isinstance(raw, list):  # 旧版: [class0_values, class1_values]
        values = raw[1]
    elif np.ndim(raw) == 3:  # 新版: (n_samples, n_features, n_classes)
        values = raw[:, :, 1]
    else:  # (n_samples, n_features)
        values = raw

    values = np.asarray(values, dtype=np.float64)
    if values.shape != (X_sample.shape[0], len(FEATURES)):
        raise ValueError(f"SHAP 输出形状异常: {values.shape}, 期望 {(X_sample.shape[0], len(FEATURES))}")
    return values


def plot_shap_summary(
    shap_values: np.ndarray,
    X_sample: np.ndarray,
    path: Path,
    cjk_font: Optional[str],
) -> None:
    """绘制 SHAP 蜂群图（全局特征贡献），特征名使用契约内部英文名。"""
    title = (
        f"LightGBM 全局特征贡献（TreeSHAP, n={len(X_sample)}）"
        if cjk_font
        else f"LightGBM Global Feature Attribution (TreeSHAP, n={len(X_sample)})"
    )
    xlabel = "SHAP value（对攻击概率的推动量）" if cjk_font else "SHAP value (impact on attack probability)"

    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=FEATURES,
        max_display=len(FEATURES),
        show=False,
        plot_type="dot",
    )
    fig = plt.gcf()
    fig.set_size_inches(9.0, 6.6)
    ax = plt.gca()
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close("all")


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="阶段二: 多模型对比 / 阈值调优 / SHAP 全局解释",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train", default=str(DEFAULT_TRAIN), help="训练集 parquet")
    parser.add_argument("--test", default=str(DEFAULT_TEST), help="测试集 parquet")
    parser.add_argument("--model-out", default=str(DEFAULT_MODEL), help="LightGBM 模型输出")
    parser.add_argument("--explainer-out", default=str(DEFAULT_EXPLAINER), help="TreeExplainer 输出")
    parser.add_argument("--cm-out", default=str(DEFAULT_CM_PNG), help="混淆矩阵图片输出")
    parser.add_argument("--shap-out", default=str(DEFAULT_SHAP_PNG), help="SHAP 蜂群图输出")
    parser.add_argument("--shap-sample", type=int, default=2000, help="用于 SHAP 的测试样本数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--skip-slow-models",
        action="store_true",
        help="跳过 Random Forest / MLP（快速调试用，不作为论文实验）",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    force_utf8_stdio()
    args = parse_args(argv)
    started_all = time.perf_counter()

    hr("阶段二：多模型对比训练 / 低误报阈值调优 / 全局可解释性")
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"特征契约  : {len(FEATURES)} 维 ({FEATURES[0]} ... {FEATURES[-1]})")
    print(f"部署阈值  : {DEPLOY_THRESHOLD}")

    cjk_font = setup_matplotlib()
    print(f"中文字体  : {cjk_font or '未找到（图表将使用英文标签）'}")

    # ---------------- 1) 数据 ----------------
    hr("1. 读取样本集")
    X_train, y_train, train_df = load_split(Path(args.train), "训练集")
    X_test, y_test, test_df = load_split(Path(args.test), "测试集")
    train_type_count = int(train_df[ATTACK_COL].nunique()) if ATTACK_COL in train_df.columns else 0
    test_type_count = int(test_df[ATTACK_COL].nunique()) if ATTACK_COL in test_df.columns else 0

    # ---------------- 2) 训练 ----------------
    models = build_models(args.seed)
    hr(f"2. 训练模型（{len(models)} 个）")
    if args.skip_slow_models:
        models = {k: v for k, v in models.items() if k in ("Decision Tree", "LightGBM")}
        print("[提示] --skip-slow-models 已启用，结果不完整，仅用于调试")

    fit_times: Dict[str, float] = {}
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_times[name] = time.perf_counter() - t0
        print(f"  [fit] {name:<16s} {fit_times[name]:7.2f} s")

    # ---------------- 3) 多模型对比表 ----------------
    hr("3. 多模型对比（测试集，判定阈值统一为 0.50）")
    comparison: List[Dict[str, object]] = []
    latencies: Dict[str, float] = {}
    for name, model in models.items():
        metrics = evaluate(model, X_test, y_test, threshold=0.5)
        latency = measure_latency_ms(model, X_test)
        latencies[name] = latency
        comparison.append({"model": name, **metrics, "latency": latency})

    print_md_table(
        ["模型", "Accuracy", "Precision", "Recall", "F1-Score", "FPR(误报率)", "单条推理耗时(ms)"],
        [
            [
                row["model"],
                f"{row['accuracy']:.4f}",
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['f1']:.4f}",
                f"{row['fpr']:.4f}",
                f"{row['latency']:.6f}",
            ]
            for row in comparison
        ],
    )
    print("\n注: FPR = FP / (FP + TN)，即正常流量被误判为攻击的比例；耗时含预测全流程。")

    print("\n训练耗时（同一台机器，便于论文第 3 章说明可复现性）:")
    print_md_table(
        ["模型", "训练耗时(s)"],
        [[name, f"{fit_times[name]:.2f}"] for name in models],
    )

    # ---------------- 4) 阈值调优 ----------------
    hr(f"4. LightGBM 低误报阈值调优（阈值网格 {list(THRESHOLD_GRID)}）")
    lgbm = models["LightGBM"]
    proba_test = lgbm.predict_proba(X_test)[:, 1]
    sweep = threshold_sweep(proba_test, y_test, THRESHOLD_GRID)

    print_md_table(
        ["阈值", "Precision", "Recall", "F1-Score", "FPR(误报率)", "告警数(TP+FP)", "误报数(FP)"],
        [
            [
                f"{row['threshold']:.2f}",
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['f1']:.4f}",
                f"{row['fpr']:.4f}",
                f"{row['flagged']:,}",
                f"{row['fp']:,}",
            ]
            for row in sweep
        ],
    )

    base = sweep[0]
    deploy = next(r for r in sweep if abs(r["threshold"] - DEPLOY_THRESHOLD) < 1e-9)
    fpr_drop = 1.0 - deploy["fpr"] / base["fpr"] if base["fpr"] else 0.0
    print(
        f"\n结论: 阈值 0.50 -> {DEPLOY_THRESHOLD:.2f} 时, "
        f"FPR {base['fpr']:.4f} -> {deploy['fpr']:.4f} (下降 {fpr_drop * 100:.1f}%), "
        f"Recall {base['recall']:.4f} -> {deploy['recall']:.4f} "
        f"(损失 {(base['recall'] - deploy['recall']) * 100:.1f} 个百分点), "
        f"误报条数 {base['fp']:,} -> {deploy['fp']:,}。"
    )

    # ---------------- 5) 混淆矩阵 ----------------
    hr(f"5. LightGBM 混淆矩阵（0.50 与 {DEPLOY_THRESHOLD:.2f} 双阈值对比）")
    cm_path = Path(args.cm_out)
    plot_confusion_matrices(y_test, proba_test, cm_path, cjk_font)
    cm_main = confusion_matrix(y_test, (proba_test >= 0.5).astype(np.int8), labels=[0, 1])
    print("阈值 0.50 的混淆矩阵 [[TN, FP], [FN, TP]]:")
    print_md_table(
        ["", "预测正常", "预测攻击"],
        [
            ["真实正常", f"{cm_main[0, 0]:,}", f"{cm_main[0, 1]:,}"],
            ["真实攻击", f"{cm_main[1, 0]:,}", f"{cm_main[1, 1]:,}"],
        ],
    )
    print(f"[保存] {cm_path}  ({cm_path.stat().st_size / 1024:.1f} KB)")

    # 5.1 分攻击类型的检出率：定位漏报到底集中在哪一类攻击上
    if ATTACK_COL in test_df.columns:
        print("\n分攻击类型检出率（阈值 0.50，攻击类型按检出率升序）:")
        pred_main = (proba_test >= 0.5).astype(np.int8)
        detail = pd.DataFrame(
            {
                "attack_type": test_df[ATTACK_COL].astype(str).to_numpy(),
                "y": y_test,
                "pred": pred_main,
            }
        )
        grouped = (
            detail.groupby("attack_type", observed=True)
            .agg(n=("y", "size"), flagged=("pred", "sum"))
            .reset_index()
        )
        grouped["rate"] = grouped["flagged"] / grouped["n"]
        grouped["is_benign"] = grouped["attack_type"].str.lower().eq("benign")
        grouped = grouped.sort_values(["is_benign", "rate"])
        print_md_table(
            ["攻击类型", "样本数", "判为攻击数", "比率"],
            [
                [row.attack_type, f"{int(row.n):,}", f"{int(row.flagged):,}", f"{row.rate:.4f}"]
                for row in grouped.itertuples()
            ],
        )
        print("注: Benign 行的比率即该类误报率(FPR)，其余行是检出率(Recall)。")

    # ---------------- 6) SHAP ----------------
    hr(f"6. 全局可解释性：TreeSHAP（随机抽取 {args.shap_sample} 条测试样本）")
    rng = np.random.default_rng(args.seed)
    sample_n = min(args.shap_sample, len(X_test))
    sample_idx = rng.choice(len(X_test), size=sample_n, replace=False)
    X_sample = X_test[sample_idx]

    explainer = build_explainer(lgbm)
    shap_values = shap_values_for_attack_class(explainer, X_sample)

    print(f"  SHAP 值形状: {shap_values.shape} (样本 x 特征), 取攻击类 class 1")
    base_value = float(np.ravel(explainer.expected_value)[-1])
    print(f"  TreeExplainer expected_value: {base_value:.6f} (log-odds 空间, 非概率)")
    print(f"  -> 基准攻击概率 sigmoid({base_value:.4f}) = {1.0 / (1.0 + np.exp(-base_value)):.4f}"
          f" (测试集攻击占比 {y_test.mean():.4f})")
    print("     阶段三做单条解释时, 需对 sum(SHAP)+expected_value 取 sigmoid 才是概率。")

    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(importance)[::-1]
    print("\n  全局特征重要性排名（全部 12 维，mean |SHAP|，单位: 对攻击概率的绝对推动量）:")
    print_md_table(
        ["排名", "特征", "中文名", "mean |SHAP|", "相对占比"],
        [
            [
                str(rank),
                FEATURES[idx],
                _feature_cn(FEATURES[idx]),
                f"{importance[idx]:.6f}",
                f"{100 * importance[idx] / importance.sum():.2f}%",
            ]
            for rank, idx in enumerate(order[: len(FEATURES)], start=1)
        ],
    )

    shap_path = Path(args.shap_out)
    plot_shap_summary(shap_values, X_sample, shap_path, cjk_font)
    print(f"[保存] {shap_path}  ({shap_path.stat().st_size / 1024:.1f} KB)")

    # ---------------- 7) 持久化 ----------------
    hr("7. 模型与解释器持久化")
    model_path = Path(args.model_out)
    explainer_path = Path(args.explainer_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    explainer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm, model_path, compress=3)
    joblib.dump(explainer, explainer_path, compress=3)
    print(f"[保存] {model_path}  ({model_path.stat().st_size / 1024:.1f} KB)")
    print(f"[保存] {explainer_path}  ({explainer_path.stat().st_size / 1024:.1f} KB)")

    # 回读校验：确保阶段三/四/五能直接加载
    reloaded = joblib.load(model_path)
    same = np.allclose(reloaded.predict_proba(X_test[:200])[:, 1], lgbm.predict_proba(X_test[:200])[:, 1])
    print(f"[校验] 回读模型与内存模型预测一致: {same}")

    reloaded_explainer = joblib.load(explainer_path)
    reloaded_shap = shap_values_for_attack_class(reloaded_explainer, X_test[:5])
    print(f"[校验] 回读解释器可用, 单批 SHAP 形状: {reloaded_shap.shape}")

    # ---------------- 8) 汇总 ----------------
    hr("8. 实验结论摘要")
    best_f1 = max(comparison, key=lambda r: float(r["f1"]))  # type: ignore[arg-type]
    best_fpr = min(comparison, key=lambda r: float(r["fpr"]))  # type: ignore[arg-type]
    print(f"- 最佳 F1   : {best_f1['model']} ({float(best_f1['f1']):.4f})")
    print(f"- 最低 FPR  : {best_fpr['model']} ({float(best_fpr['fpr']):.4f})")
    print(f"- LightGBM 单条推理: {latencies['LightGBM']:.6f} ms "
          f"(约 {1.0 / max(latencies['LightGBM'] / 1000.0, 1e-12):,.0f} 条/秒)")
    print(f"- 部署阈值 {DEPLOY_THRESHOLD}: FPR={deploy['fpr']:.4f}, Recall={deploy['recall']:.4f}")
    print(f"- 训练集攻击类型: {train_type_count} 类 | 测试集: {test_type_count} 类 "
          f"(跨战役、含未见攻击类型)")
    print(f"\n[完成] 总耗时 {time.perf_counter() - started_all:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
