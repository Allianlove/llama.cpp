# lab — 端侧小模型推理评测

本目录是《计算机组成原理》课程项目「题目（一）AI 推理与搜索」的全部增量内容，放在 upstream `llama.cpp` 的 fork 内，与上游代码严格隔离：**不在本目录之外修改任何文件**，除非是为向上游提 PR 而单独切出的 `upstream/*` 分支。

项目要回答一个问题：在单机端侧（i7-13650HX + 16 GB + RTX 4070 Laptop）上，Qwen3-0.6B / 1.7B 的解码速度上限由什么决定，通过哪些手段可以逼近它。

## 结论摘要

- 解码阶段受**内存带宽**限制而非算力限制：实测只读有效带宽 6 线程 34.85 GB/s，20 线程 39.49 GB/s（仅 +13.3%），读写内核峰值 48.94 GB/s，为 DDR5-5600 双通道理论峰值的 54.6%。
- 带宽饱和点与**性能核数量**（6）重合，线程数超过性能核后边际收益不足 15%。
- 一阶模型 `R_tg ≈ η · BW_eff / W` 给出 0.6B 在 Q4_K_M 下的上限 97.3 token/s；η 的经验区间为 0.4–0.7。
- KV cache 每 token 112 KiB（FP16），4096 上下文时达 448 MiB，**超过同模型 Q4_K_M 权重体积**，长上下文场景须先做 KV 量化再规划容量。

完整推导与数据见 `docs/MODEL.md` 与资料仓库中的实验报告。

## 目录

```
lab/
├── bench/            评测脚本（环境快照、带宽基准、矩阵驱动、出图）
├── configs/          模型清单、实验矩阵
├── scripts/          权重下载、结果汇总
├── results/          汇总后的 CSV（原始输出不入库）
├── figures/          报告与 PPT 共用图，300 dpi
└── docs/             架构说明与模型推导
```

## 四步复现

```powershell
# 0. 依赖
python -m pip install -r lab/requirements.txt

# 1. 环境快照（写入 JSON，归档到资料仓库）
python lab/bench/collect_env.py --out lab/results/env.json

# 2. 标定内存带宽（约 30 秒，产出 results/thread_scaling.csv 与三张图）
python lab/bench/mem_bw.py
python lab/bench/make_figures.py

# 3. 下载权重（按 configs/models.json，含 SHA-256 校验）
powershell -ExecutionPolicy Bypass -File lab/scripts/fetch_models.ps1

# 4. 跑实验矩阵（单组约 1-5 分钟；--dry-run 先看命令）
python lab/bench/bench_matrix.py --exp E1 --dry-run
python lab/bench/bench_matrix.py --exp E1
python lab/scripts/summarize.py
```

`bench_matrix.py` 支持断点续跑：已完成的配置按 `config_hash` 跳过，重复执行只会补齐缺失组合。

## 实验分组

| 组 | 目的 | 变化量 | 产物 |
|---|---|---|---|
| E1 | 线程扩展性 | 线程 1/2/4/6/8/14/20 | `e1_threads.csv` |
| E2 | 量化档位 | Q4_K_M / Q8_0 / FP16 | `e2_quant.csv` |
| E3 | 后端对比 | CPU / CUDA 全卸载 / 部分卸载 | `e3_backend.csv` |
| E4 | 上下文与 KV | ctx 512–8192 × KV f16/q8_0 | `e4_context.csv` |
| E5 | 微批调优 | 批大小 128/256/512 | `e5_batch.csv` |

## 指标口径

- `pp_ts`：预填充吞吐，固定 512 token，取 llama-bench 的 pp 项。
- `tg_ts`：解码吞吐，固定 128 token，取 llama-bench 的 tg 项。
- `peak_rss_mb`：进程树常驻集峰值，由外部 100 ms 采样得到，不由被测程序自报。
- `eta`：实测解码吞吐与理论上限之比，用于判断实现质量。

测量约定：先预热一次完整生成；每组重复 5 次取中位数；实验期间关闭浏览器等占用带宽的进程；同一电源模式下运行。

## 注意事项

1. `llama-bench` 没有独立的上下文长度参数，`ctx` 由「提示长度 + 生成长度」逼近：`p = ctx - n_gen`，CSV 中的 `ctx` 列为目标值。
2. CUDA 组需要 `-ngl` 大于 0 且构建时启用 CUDA 后端；构建缺失时脚本给出提示并跳过该组，不会中断整轮。
3. `lab/models/` 与 `results/raw/` 已在 `.gitignore` 中，权重与原始日志不进 Git；原始日志归档到资料仓库 `30_logs/raw/`。
4. 改动上游文件前先确认分支：属于实验的改动留在 `lab/*`，属于上游修复的从 `upstream/master` 切 `upstream/*` 分支。
