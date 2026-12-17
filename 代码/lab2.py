"""lab2.py —— 实验 2：多元线性回归与逻辑回归。

用法（详见同目录“运行方法.txt”）：
    python lab2.py --task reg        # 只跑回归
    python lab2.py --task clf        # 只跑分类
    python lab2.py --task all        # 两组都跑（默认）
    python lab2.py --task all --epochs 300 --out ../results

脚本内部包含 6 处 TODO（均已补全），分别位于：
    TODO-1 回归模型定义      TODO-2 回归训练一步
    TODO-3 分类模型定义      TODO-4 分类训练一步
    TODO-5 混淆矩阵统计      TODO-6 准确率计算
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from lab_utils import (classification_metrics, load_classification,
                       load_regression, regression_metrics, save_csv, save_json,
                       set_seed)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160


# --------------------------------------------------------------------------- #
# 训练：多元线性回归
# --------------------------------------------------------------------------- #
def train_regression(Xtr, ytr, Xva, yva, lr, batch, epochs, seed=42):
    """mini-batch + Adam 训练多元线性回归（目标已标准化），返回 history 与模型。"""
    set_seed(seed)
    n_features = Xtr.shape[1]
    # TODO-1：多元线性回归模型 —— n_features 维输入，输出 1 个连续值
    model = nn.Linear(n_features, 1)
    criterion = nn.MSELoss()                       # 回归损失：均方误差
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = {k: [] for k in ("epoch", "train_loss", "train_mse", "val_mse", "val_mse_std", "val_r2")}
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            # TODO-2：前向 → 损失 → 反向 → 更新
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        train_mse_std, _ = regression_metrics(model, Xtr, ytr)
        val_mse_std, val_r2 = regression_metrics(model, Xva, yva)
        history["epoch"].append(epoch)
        history["train_loss"].append(total / len(Xtr))
        history["train_mse"].append(train_mse_std)
        history["val_mse_std"].append(val_mse_std)
        history["val_mse"].append(val_mse_std)      # 单位换算在 run_one 里统一处理
        history["val_r2"].append(val_r2)
    return model, history


# --------------------------------------------------------------------------- #
# 训练：逻辑回归（二分类）
# --------------------------------------------------------------------------- #
def train_classification(Xtr, ytr, Xva, yva, lr, batch, epochs, seed=42, loss="ce"):
    set_seed(seed)
    n_features = Xtr.shape[1]
    # TODO-3：逻辑回归模型 —— n_features 维输入映射到 2 个类别的 logits
    model = nn.Linear(n_features, 2)
    # 对照实验：loss="mse" 时用均方误差训练同一模型（softmax 概率 vs one-hot）
    criterion = nn.CrossEntropyLoss() if loss == "ce" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = {k: [] for k in ("epoch", "train_loss", "val_ce", "val_acc", "train_acc")}
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            # TODO-4：前向 → 交叉熵 → 反向 → 更新
            if criterion.__class__ is nn.MSELoss:
                out = torch.softmax(model(xb), dim=1)
                target = torch.zeros_like(out).scatter_(1, yb.view(-1, 1), 1.0)
                loss = criterion(out, target)
            else:
                loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        val_ce, val_acc = classification_metrics(model, Xva, yva)
        _, train_acc = classification_metrics(model, Xtr, ytr)
        history["epoch"].append(epoch)
        history["train_loss"].append(total / len(Xtr))
        history["val_ce"].append(val_ce)
        history["val_acc"].append(val_acc)
        history["train_acc"].append(train_acc)
    return model, history


# --------------------------------------------------------------------------- #
# 参考解：闭式最小二乘 / sklearn 逻辑回归，用来判断训练是否收敛到最优
# --------------------------------------------------------------------------- #
def reference_metrics():
    d = load_diabetes()
    Xtr, Xva, ytr, yva = train_test_split(
        d.data.astype(np.float64), d.target.astype(np.float64),
        test_size=0.2, random_state=42)
    sc = StandardScaler().fit(Xtr)
    ols = LinearRegression().fit(sc.transform(Xtr), ytr)
    pred = ols.predict(sc.transform(Xva))
    resid = float(np.sum((pred - yva) ** 2))
    ss_tot = float(np.sum((yva - yva.mean()) ** 2))
    reg_ref = {"val_mse": resid / len(yva), "val_r2": 1 - resid / ss_tot,
               "n_features": int(Xtr.shape[1]), "n_train": int(len(ytr)), "n_val": int(len(yva))}

    c = load_breast_cancer()
    Xtr, Xva, ytr, yva = train_test_split(
        c.data, c.target, test_size=0.2, random_state=42, stratify=c.target)
    sc = StandardScaler().fit(Xtr)
    lrm = LogisticRegression(max_iter=5000).fit(sc.transform(Xtr), ytr)
    clf_ref = {"val_acc": float((lrm.predict(sc.transform(Xva)) == yva).mean()),
               "n_features": int(c.data.shape[1]), "n_train": int(len(ytr)), "n_val": int(len(yva))}
    return reg_ref, clf_ref


# --------------------------------------------------------------------------- #
# 单次实验 + 结果落盘
# --------------------------------------------------------------------------- #
def run_one(task, name, cfg, data, out_root, epochs):
    t0 = time.perf_counter()
    if task == "reg":
        Xtr, ytr, Xva, yva, _, y_stats = data
        model, hist = train_regression(Xtr, ytr, Xva, yva, epochs=epochs, **cfg)
        std = y_stats["std"]
        # 把标准化单位的 MSE 换算回原始单位（mg/dL）
        hist["val_mse"] = [v * std ** 2 for v in hist["val_mse_std"]]
        hist["train_mse_orig"] = [v * std ** 2 for v in hist["train_mse"]]
        val_mse_std, val_r2 = regression_metrics(model, Xva, yva)
        train_mse_std, _ = regression_metrics(model, Xtr, ytr)
        best = int(np.argmin(hist["val_mse"]))
        thr = hist["val_mse"][best] * 1.02
        hit = next((e for e, v in zip(hist["epoch"], hist["val_mse"]) if v <= thr), epochs)
        metrics = {"task": task, "name": name, "lr": cfg["lr"], "batch": cfg["batch"],
                   "epochs": epochs, "steps_per_epoch": int(np.ceil(len(Xtr) / cfg["batch"])),
                   "train_mse_std": train_mse_std, "val_mse_std": val_mse_std,
                   "train_mse": train_mse_std * std ** 2, "val_mse": val_mse_std * std ** 2,
                   "val_r2": val_r2, "best_val_mse": min(hist["val_mse"]),
                   "best_epoch": best + 1, "epoch_to_2pct": hit,
                   "wall_time_s": round(time.perf_counter() - t0, 2),
                   "w_norm": float(model.weight.detach().norm()),
                   "w": model.weight.detach().numpy().ravel().round(4).tolist(),
                   "b": round(float(model.bias.item()), 4),
                   "y_mean": y_stats["mean"], "y_std": std}
        rows = [[e, a, b, c, d, f] for e, a, b, c, d, f in zip(
            hist["epoch"], hist["train_loss"], hist["train_mse_orig"],
            hist["val_mse"], hist["val_mse_std"], hist["val_r2"])]
        save_csv(rows, f"{out_root}/{name}/history.csv",
                 ["epoch", "train_loss_std", "train_mse_mgdl", "val_mse_mgdl", "val_mse_std", "val_r2"])
    else:
        Xtr, ytr, Xva, yva, _, _ = data
        model, hist = train_classification(Xtr, ytr, Xva, yva, epochs=epochs, **cfg)
        is_mse = cfg.get("loss", "ce") == "mse"
        val_ce, val_acc = classification_metrics(model, Xva, yva)
        best = int(np.argmax(hist["val_acc"]))
        metrics = {"task": task, "name": name, "lr": cfg["lr"], "batch": cfg["batch"],
                   "epochs": epochs, "steps_per_epoch": int(np.ceil(len(Xtr) / cfg["batch"])),
                   "val_acc": val_acc, "val_ce": val_ce, "best_val_acc": hist["val_acc"][best],
                   "best_epoch": best + 1,
                   "epoch_to_99pct": next((e for e, v in zip(hist["epoch"], hist["val_acc"])
                                           if v >= hist["val_acc"][best] - 0.005), epochs),
                   "val_acc_loss": hist["val_acc"][best] - val_acc,
                   "wall_time_s": round(time.perf_counter() - t0, 2)}
        rows = [[e, a, b, c, d] for e, a, b, c, d in zip(
            hist["epoch"], hist["train_loss"], hist["val_ce"], hist["val_acc"], hist["train_acc"])]
        save_csv(rows, f"{out_root}/{name}/history.csv",
                 ["epoch", "train_loss", "val_ce", "val_acc", "train_acc"])

    save_json({**cfg, "task": task, "epochs": epochs, "seed": 42, "optimizer": "Adam"},
              f"{out_root}/{name}/config.json")
    save_json(metrics, f"{out_root}/{name}/metrics.json")
    return model, hist, metrics


# --------------------------------------------------------------------------- #
# 作图
# --------------------------------------------------------------------------- #
LABELS = {"reg_baseline": "基线 lr=0.01,b=32", "reg_lr0.001": "lr=0.001",
          "reg_lr0.1": "lr=0.1", "reg_lr0.5": "lr=0.5",
          "reg_batch8": "batch=8", "reg_batch128": "batch=128",
          "clf_baseline": "基线 lr=0.01,b=32", "clf_lr0.001": "lr=0.001",
          "clf_lr0.1": "lr=0.1", "clf_lr0.5": "lr=0.5",
          "clf_batch8": "batch=8", "clf_batch128": "batch=128"}
COLORS = ["#1f77b4", "#7f7f7f", "#d62728", "#2ca02c"]


def smooth(vals, k=5):
    """滑动平均，仅用于作图（CSV 与表格使用未平滑的原始值）。"""
    if len(vals) < k:
        return list(vals)
    out, acc = [], 0.0
    for i, v in enumerate(vals):
        acc += v
        if i >= k:
            acc -= vals[i - k]
        out.append(acc / min(i + 1, k))
    return out


def plot_reg_curves(models_hist, out, ref_mse):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.7))
    groups = [("（a）学习率（batch = 32）", ["reg_lr0.001", "reg_baseline", "reg_lr0.1", "reg_lr0.5"]),
              ("（b）批大小（lr = 0.01）", ["reg_batch8", "reg_baseline", "reg_batch128"])]
    for ax, (title, names) in zip(axes[:2], groups):
        for i, n in enumerate(names):
            h = models_hist[n]
            ax.plot(h["epoch"], smooth(h["val_mse"]), label=LABELS[n], color=COLORS[i], lw=1.7)
        ax.axhline(ref_mse, color="#888888", lw=1.0, ls="-.",
                   label=f"闭式最小二乘 {ref_mse:.0f}")
        ax.set_yscale("log")
        ax.set_ylim(2700, 6000)
        ax.text(0.03, 0.05, "曲线为 5 轮滑动平均；lr=0.5 峰值超出纵轴范围",
                transform=ax.transAxes, fontsize=7, color="#555555")
        ax.set_xlabel("epoch")
        ax.set_ylabel("验证集 MSE（mg/dL²，对数坐标）")
        ax.set_title(title)
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7.5)
    h = models_hist["reg_baseline"]
    axes[2].plot(h["epoch"], smooth(h["train_mse_orig"]), label="训练集 MSE", color="#1f77b4")
    axes[2].plot(h["epoch"], smooth(h["val_mse"]), label="验证集 MSE", color="#d62728", ls="--")
    axes[2].axhline(ref_mse, color="#888888", lw=1.0, ls="-.")
    axes[2].set_yscale("log")
    axes[2].set_ylim(2700, 4000)
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("MSE（mg/dL²，对数坐标）")
    axes[2].set_title("（c）基线：训练 / 验证曲线")
    axes[2].grid(alpha=0.3, ls=":")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_reg_fit(model, data, out, metrics):
    Xtr, ytr, Xva, yva, _, y_stats = data
    model.eval()
    with torch.no_grad():
        pred = model(Xva).numpy().ravel() * y_stats["std"] + y_stats["mean"]
    true = yva.numpy().ravel() * y_stats["std"] + y_stats["mean"]
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    ax.scatter(true, pred, s=16, alpha=0.75, color="#1f77b4", edgecolor="none",
               label="验证集样本（89 个）")
    lo, hi = min(true.min(), pred.min()) - 5, max(true.max(), pred.max()) + 5
    ax.plot([lo, hi], [lo, hi], color="#d62728", lw=1.2, ls="--", label="理想 y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("真实目标值（mg/dL）")
    ax.set_ylabel("预测值（mg/dL）")
    ax.set_title("基线模型：预测值 vs 真实值")
    ax.text(0.04, 0.96, f"MSE = {metrics['val_mse']:.0f} mg/dL²\nR² = {metrics['val_r2']:.3f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(fc="white", ec="#cccccc", alpha=0.9))
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_clf_curves(models_hist, out, ref_acc):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.7))
    groups = [("（a）学习率（batch = 32）", ["clf_lr0.001", "clf_baseline", "clf_lr0.1", "clf_lr0.5"]),
              ("（b）批大小（lr = 0.01）", ["clf_batch8", "clf_baseline", "clf_batch128"])]
    for ax, (title, names) in zip(axes[:2], groups):
        for i, n in enumerate(names):
            h = models_hist[n]
            ax.plot(h["epoch"], [v * 100 for v in smooth(h["val_acc"])], label=LABELS[n],
                    color=COLORS[i], lw=1.7)
        ax.axhline(ref_acc * 100, color="#888888", lw=1.0, ls="-.",
                   label=f"sklearn 参考 {ref_acc*100:.2f}%")
        ax.set_xlabel("epoch")
        ax.set_ylabel("验证集准确率（%）")
        ax.set_ylim(88, 100.5)
        ax.set_title(title)
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.text(0.03, 0.04, "曲线为 5 轮滑动平均", transform=ax.transAxes,
                fontsize=7, color="#555555")
    h = models_hist["clf_baseline"]
    axes[2].plot(h["epoch"], smooth(h["train_loss"]), label="训练集 CE", color="#1f77b4")
    axes[2].plot(h["epoch"], smooth(h["val_ce"]), label="验证集 CE", color="#d62728", ls="--")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("交叉熵（对数坐标）")
    axes[2].set_title("（c）基线：训练 / 验证损失")
    axes[2].grid(alpha=0.3, ls=":")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(model, data, out):
    Xtr, ytr, Xva, yva, _, _ = data
    model.eval()
    with torch.no_grad():
        pred = model(Xva).argmax(dim=1).numpy()
    true = yva.numpy()
    # TODO-5：统计 2×2 混淆矩阵（行=真实类别，列=预测类别）
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    # TODO-6：准确率 = 对角线之和 / 样本总数
    acc = float(cm.trace() / cm.sum())

    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    im = ax.imshow(cm, cmap="Blues")
    names = ["恶性（0）", "良性（1）"]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "#222222", fontsize=13)
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(f"基线模型混淆矩阵（准确率 {acc*100:.2f}%）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return cm, acc


def plot_summary(summary, out):
    """把两任务的最终指标画成条形图，便于横向对比各配置。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.6))
    reg = summary["reg"]
    names = [r["name"].replace("reg_", "").replace("baseline", "基线") for r in reg]
    vals = [r["val_mse"] for r in reg]
    colors = ["#1f77b4" if "baseline" in r["name"] else "#9ecae1" for r in reg]
    axes[0].bar(range(len(reg)), vals, color=colors, edgecolor="#444444", lw=0.5)
    axes[0].axhline(summary["reference"]["reg_ols"]["val_mse"], color="#d62728",
                    ls="--", lw=1.2, label="闭式最小二乘 2900")
    axes[0].set_xticks(range(len(reg)), names, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("验证集 MSE（mg/dL²）")
    axes[0].set_title("（a）回归任务：各配置的验证 MSE")
    axes[0].set_ylim(2700, 4400)
    for i, v in enumerate(vals):
        axes[0].text(i, v + 25, f"{v:.0f}", ha="center", fontsize=7.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3, ls=":")

    clf = summary["clf"]
    names = [r["name"].replace("clf_", "").replace("baseline", "基线") for r in clf]
    vals = [r["val_acc"] * 100 for r in clf]
    colors = ["#1f77b4" if "baseline" in r["name"] else "#9ecae1" for r in clf]
    axes[1].bar(range(len(clf)), vals, color=colors, edgecolor="#444444", lw=0.5)
    axes[1].axhline(summary["reference"]["clf_sklearn"]["val_acc"] * 100, color="#d62728",
                    ls="--", lw=1.2, label="sklearn 参考 98.25%")
    axes[1].set_xticks(range(len(clf)), names, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("验证集准确率（%）")
    axes[1].set_title("（b）分类任务：各配置的验证准确率")
    axes[1].set_ylim(90, 100.2)
    for i, v in enumerate(vals):
        axes[1].text(i, v + 0.12, f"{v:.1f}", ha="center", fontsize=7.5)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3, ls=":")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="实验 2：多元线性回归与逻辑回归")
    ap.add_argument("--task", default="all", choices=["reg", "clf", "all"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", default="../results")
    args = ap.parse_args()

    out_root = os.path.abspath(args.out)
    fig_dir = os.path.join(out_root, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    reg_ref, clf_ref = reference_metrics()
    summary = {"reg": [], "clf": [], "reference": {"reg_ols": reg_ref, "clf_sklearn": clf_ref}}
    reg_runs, clf_runs = {}, {}

    reg_cfg = [("reg_baseline", {"lr": 0.01, "batch": 32}),
               ("reg_lr0.001", {"lr": 0.001, "batch": 32}),
               ("reg_lr0.1", {"lr": 0.1, "batch": 32}),
               ("reg_lr0.5", {"lr": 0.5, "batch": 32}),
               ("reg_batch8", {"lr": 0.01, "batch": 8}),
               ("reg_batch128", {"lr": 0.01, "batch": 128})]
    clf_cfg = [("clf_baseline", {"lr": 0.01, "batch": 32}),
               ("clf_lr0.001", {"lr": 0.001, "batch": 32}),
               ("clf_lr0.1", {"lr": 0.1, "batch": 32}),
               ("clf_lr0.5", {"lr": 0.5, "batch": 32}),
               ("clf_batch8", {"lr": 0.01, "batch": 8}),
               ("clf_batch128", {"lr": 0.01, "batch": 128})]

    if args.task in ("reg", "all"):
        data = load_regression()
        for name, cfg in reg_cfg:
            model, hist, m = run_one("reg", name, cfg, data, out_root, args.epochs)
            reg_runs[name] = (model, hist, m)
            summary["reg"].append(m)
            print(f"[reg] {name:13s} lr={cfg['lr']:<6} batch={cfg['batch']:<4} "
                  f"val_mse={m['val_mse']:9.1f} (std {m['val_mse_std']:.4f}) r2={m['val_r2']:+.4f} "
                  f"best_epoch={m['best_epoch']:3d} to2%={m['epoch_to_2pct']:3d} "
                  f"train_mse={m['train_mse']:.1f}")
        plot_reg_curves({k: v[1] for k, v in reg_runs.items()},
                        os.path.join(fig_dir, "fig1_reg_val_curves.png"),
                        reg_ref["val_mse"])
        plot_reg_fit(reg_runs["reg_baseline"][0], data,
                     os.path.join(fig_dir, "fig2_reg_pred_vs_true.png"),
                     reg_runs["reg_baseline"][2])

    if args.task in ("clf", "all"):
        data = load_classification()
        for name, cfg in clf_cfg:
            model, hist, m = run_one("clf", name, cfg, data, out_root, args.epochs)
            clf_runs[name] = (model, hist, m)
            summary["clf"].append(m)
            print(f"[clf] {name:13s} lr={cfg['lr']:<6} batch={cfg['batch']:<4} "
                  f"final_acc={m['val_acc']*100:6.2f}% ce={m['val_ce']:.4f} "
                  f"best={m['best_val_acc']*100:.2f}%@{m['best_epoch']:3d} "
                  f"to99%={m['epoch_to_99pct']:3d}")
        model, hist, m = run_one("clf", "clf_mse_loss",
                                 {"lr": 0.01, "batch": 32, "loss": "mse"},
                                 data, out_root, args.epochs)
        clf_runs["clf_mse_loss"] = (model, hist, m)
        summary["clf_mse_loss"] = m
        print(f"[clf] clf_mse_loss  lr=0.01   batch=32   final_acc={m['val_acc']*100:6.2f}% "
              f"ce={m['val_ce']:.4f} best={m['best_val_acc']*100:.2f}%@{m['best_epoch']:3d}")

        plot_clf_curves({k: v[1] for k, v in clf_runs.items() if k != "clf_mse_loss"},
                        os.path.join(fig_dir, "fig3_clf_val_acc_curves.png"),
                        clf_ref["val_acc"])
        cm, acc = plot_confusion(clf_runs["clf_baseline"][0], data,
                                 os.path.join(fig_dir, "fig4_clf_confusion.png"))
        save_json({"confusion_matrix": cm.tolist(), "val_acc": acc,
                   "labels": ["恶性(0)", "良性(1)"]},
                  os.path.join(out_root, "clf_baseline", "confusion.json"))

    if args.task == "all":
        plot_summary(summary, os.path.join(fig_dir, "fig5_config_comparison.png"))

    save_json(summary, os.path.join(out_root, "summary.json"))
    print("参考解：", json.dumps(summary["reference"], ensure_ascii=False))
    print("结果目录：", out_root)


if __name__ == "__main__":
    main()
