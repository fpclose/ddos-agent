# 基于 Python 的 DDoS 流量检测系统

毕业设计实现。**纯单向 12 维流特征** + LightGBM/TreeSHAP + 窗口级规则引擎 + 自动防火墙阻断。

## 解决的两个问题

1. **检测必须落地**：DDoS 的攻击目标就是让服务不可用，检测出来要立刻丢弃，不能只弹告警等人处理。本系统在确认攻击后自动调用 `netsh`/`iptables` 下发封禁规则，TreeSHAP 归因是**事后复盘工具**，不阻塞丢包。
2. **纯单向下的低误报**：边缘检测为了快，只看入向流量、不维护反向状态。代价是少了"有没有回包"这个信号，误报会上升。本系统通过「阈值 0.95 + 准入过滤 + 连续 2 窗口确认 + 窗口级熵/SYN 占比规则」把误报压回去。

## 环境要求

- Python 3.10+（验证环境：Python 3.12 / Windows 11）
- 抓包：Windows 需 **Npcap**（勾选 *WinPcap API-compatible Mode*）+ 管理员终端；Linux 需 root 或 `cap_net_raw`
- 自动阻断：Windows 需管理员权限（否则自动降级为模拟模式，不影响检测）

```bash
pip install -r requirements.txt
```

## 目录结构

```
ddos_xai_system/
├── data/
│   ├── raw/                      CIC-DDoS2019 原始 parquet（不入库）
│   └── processed/                清洗后样本 + 混淆矩阵 / SHAP 图
├── models/
│   ├── lgbm_ddos.pkl             12 维 LightGBM
│   ├── shap_explainer.pkl        TreeExplainer
│   └── feature_baseline.json     正常流量 mean / median / p95
├── src/
│   ├── data_cleaner.py           阶段一：清洗 + 12 维特征对齐
│   ├── train_model.py            阶段二：四模型对比 / 阈值调优 / SHAP
│   ├── xai_translator.py         阶段三：SHAP 归因 + 中文翻译
│   ├── live_sniffer.py           阶段四：纯单向抓包 + 双引擎检测
│   ├── mitigator.py              阶段四：自动防火墙阻断
│   └── app.py                    阶段五：FastAPI + WebSocket
├── web/index.html                阶段五：单页大屏
├── scripts/
│   ├── sim_traffic.py            阶段六：靶机 + 模拟流量
│   └── syn_spoof.py              阶段六：原始 socket 发 SYN
├── docs/                         答辩文档 + 图片
└── requirements.txt
```

## 运行顺序

```bash
# 阶段一：清洗（需要 data/raw/*.parquet）
python src/data_cleaner.py

# 阶段二：训练 + 阈值扫描 + SHAP（约 30 s）
python src/train_model.py

# 阶段三：归因自检
python src/xai_translator.py

# 阶段四：抓包引擎自检（免权限）
python src/live_sniffer.py --mock
python src/live_sniffer.py --list-ifaces

# 阶段五：大屏
python src/app.py                 # http://127.0.0.1:8000/

# 阶段六：双机测试
python scripts/sim_traffic.py --mode server --tcp-port 8080 --udp-port 8081
python scripts/sim_traffic.py --mode burst --target <靶机IP> --duration 15
```

## 关键指标（12 维纯单向，测试集 190,537 条）

| 模型 | F1 | FPR | 单条推理 |
|---|---|---|---|
| Decision Tree | 0.9761 | 0.0032 | 0.000075 ms |
| Random Forest | 0.9768 | 0.0038 | 0.001750 ms |
| MLP | 0.9766 | 0.0010 | 0.000515 ms |
| **LightGBM** | 0.9761 | 0.0032 | 0.002576 ms |

部署阈值 **0.95** 下：FPR **0.0009**、Recall **0.9500**。

16 维双向 → 12 维单向的代价：FPR 从 0.0005 涨到 0.0023（×4.6），靠阈值 0.95 压回 0.0009。详见 `docs/答辩汇报_12维单向版.md`。

## 12 维特征契约

`flow_duration`、`tot_fwd_pkts`、`totlen_fwd_pkts`、`fwd_pkt_len_max`、`fwd_pkt_len_mean`、`fwd_pkt_len_std`、`fwd_pkts_s`、`fwd_byts_s`、`syn_flag_cnt`、`ack_flag_cnt`、`rst_flag_cnt`、`protocol`

- 全部可由入向包算出，不需要反向状态；
- `fwd_pkts_s` / `fwd_byts_s` 统一按 `总量 ÷ 秒` 重算，离线与在线同源；
- `totlen_fwd_pkts` 统计 payload 字节（不是包总长），与 CICFlowMeter 口径一致。

## 已知限制

- **L7 应用层攻击**（完整握手的 HTTP 洪水）不在覆盖范围，需额外做应用层特征；
- **零载荷 ACK 型扫描**既不在模型能力内、也不在规则覆盖范围，属明确盲区；
- 阻断以 IP 为粒度，尚未支持端口级/限速/TTL 等细粒度策略。
