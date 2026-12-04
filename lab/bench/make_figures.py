import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["Microsoft YaHei", "SimHei", "DengXian"]:
    try:
        font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [name]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)


def fig_thread_scaling():
    rows = list(csv.DictReader(open(os.path.join(HERE, "results", "thread_scaling.csv"), encoding="utf-8")))
    x = [int(r["threads"]) for r in rows]
    r_read = [float(r["read_GBs"]) for r in rows]
    r_copy = [float(r["copy_GBs"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=300)
    ax.plot(x, r_read, "o-", color="#2f5597", lw=1.6, ms=4.5, label="只读内核（权重流读取）")
    ax.plot(x, r_copy, "s-", color="#c55a11", lw=1.6, ms=4.0, label="读写内核（拷贝）")
    ax.axhline(89.6, ls="--", lw=1.0, color="#808080")
    ax.text(1.15, 91, "DDR5-5600 双通道理论峰值 89.6 GB/s", fontsize=8, color="#606060")
    ax.axvline(6, ls=":", lw=1.0, color="#a6a6a6")
    ax.text(6.2, 8, "性能核数量（6）", fontsize=8, color="#606060")
    ax.set_xlabel("工作线程数")
    ax.set_ylabel("有效带宽 / (GB·s$^{-1}$)")
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    p = os.path.join(OUT, "fig1_thread_scaling.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_kv_growth():
    # Qwen3-0.6B: 28 层, 8 个 KV 头, head_dim 128
    kv_f16_per_token = 2 * 28 * 8 * 128 * 2          # Byte
    kv_q8_per_token = 2 * 28 * 8 * 128 * 1 + 28 * 8 * 128 * 2 / 8  # 近似：q8_0 数据 1 B + scale
    ctx = [512, 1024, 2048, 4096, 8192, 16384]
    y16 = [kv_f16_per_token * c / 1024 ** 3 for c in ctx]
    y8 = [kv_q8_per_token * c / 1024 ** 3 for c in ctx]

    fig, ax = plt.subplots(figsize=(6.0, 3.3), dpi=300)
    ax.plot(ctx, y16, "o-", color="#2f5597", lw=1.6, ms=4, label="KV cache，FP16")
    ax.plot(ctx, y8, "s-", color="#c55a11", lw=1.6, ms=3.6, label="KV cache，Q8_0")
    ax.axhline(0.37, ls="--", lw=1.0, color="#548235")
    ax.text(600, 0.395, "Qwen3-0.6B 权重体积（Q4_K_M，约 0.37 GB）", fontsize=8, color="#375623")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctx)
    ax.set_xticklabels([str(c) for c in ctx])
    ax.set_xlabel("上下文长度 / token")
    ax.set_ylabel("显存或内存占用 / GB")
    ax.grid(alpha=0.25, ls="--", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    p = os.path.join(OUT, "fig2_kv_growth.png")
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_decode_bound():
    bw = 36.0
    models = [
        ("Qwen3-0.6B\nQ4_K_M", 0.37),
        ("Qwen3-0.6B\nQ8_0", 0.61),
        ("Qwen3-0.6B\nFP16", 1.19),
        ("Qwen3-1.7B\nQ4_K_M", 1.05),
        ("Qwen3-1.7B\nQ8_0", 1.76),
        ("Qwen3-1.7B\nFP16", 3.40),
    ]
    labels = [m[0] for m in models]
    vals = [round(bw / m[1], 1) for m in models]

    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=300)
    bars = ax.bar(range(len(vals)), vals, color=["#2f5597"] * 3 + ["#c55a11"] * 3, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:g}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("解码速度理论上限 / (token·s$^{-1}$)")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.25, ls="--", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    p = os.path.join(OUT, "fig3_decode_bound.png")
    fig.savefig(p)
    plt.close(fig)
    return p


if __name__ == "__main__":
    for f in (fig_thread_scaling, fig_kv_growth, fig_decode_bound):
        print(f())
