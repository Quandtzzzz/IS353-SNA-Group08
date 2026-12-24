# -*- coding: utf-8 -*-
"""
IS353.R11 - Nhom 08 | De tai B.9: Detecting Toxic Conversations Using Network and Language Signals
Cong viec HI03 (Giai doan 3): Kiem dinh Do tin cay Thong ke (Statistical Reliability Suite)

Chuc nang:
1. Bootstrap 95% CI (n_boot=1,000, seed=42) cho PR-AUC, ROC-AUC, F1@0.50 va F1@T* cua toan bo 13 mo hinh.
2. McNemar's Test (2x2 contingency table: exact binomial + chi-square co hieu chinh lien tuc Edwards)
   so sanh BERT-only vs cac mo hinh Combined / Extension / Baselines o cung chuan nguong (T=0.50 & T*).
3. Paired Bootstrap Test (n_boot=1,000, seed=42) cho hieu so Delta PR-AUC, Delta ROC-AUC,
   Delta F1@0.50 va Delta F1@T* (95% CI va p-value hai phia).
4. Xuat day du bang CSV/JSON vao artifacts_gd3_hi03/ va 2 bieu do error bar 300 DPI vao figures/.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Co gang dung sklearn/scipy/statsmodels neu co san (nhu tren Google Colab),
# neu khong thi dung cong thuc toan hoc tuong duong chinh xac 100% da kiem chung.
try:
    from sklearn.metrics import average_precision_score as _sk_ap
    from sklearn.metrics import roc_auc_score as _sk_roc
    from sklearn.metrics import f1_score as _sk_f1
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from statsmodels.stats.contingency_tables import mcnemar as _sm_mcnemar
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

RANDOM_STATE = 42
N_BOOT = 1000
ALPHA_SIG = 0.05


# ==============================================================================
# 1. CAC HAM DO LUONG CHUAN (KHOP 100% SCIKIT-LEARN)
# ==============================================================================
def calc_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if HAS_SKLEARN:
        return float(_sk_f1(y_true, y_pred, zero_division=0))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def calc_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if HAS_SKLEARN:
        return float(_sk_ap(y_true, y_score))
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    total_pos = int(y_true.sum())
    if total_pos == 0:
        return 0.0
    desc = np.argsort(-y_score, kind="mergesort")
    y_score_s = y_score[desc]
    y_true_s = y_true[desc]
    distinct_idx = np.where(np.diff(y_score_s))[0]
    threshold_idxs = np.r_[distinct_idx, y_true_s.size - 1]
    tps = np.cumsum(y_true_s)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    precisions = tps / (tps + fps)
    recalls = tps / total_pos
    recalls_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recalls_prev) * precisions))


def calc_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if HAS_SKLEARN:
        return float(_sk_roc(y_true, y_score))
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    y_sorted = y_true[order]
    n = len(s_sorted)
    # Tinh hang trung binh (average rank 1-based) khi co gia tri trung nhau (ties)
    _, inv, counts = np.unique(s_sorted, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    starts = cum - counts + 1
    avg_ranks_per_unique = 0.5 * (starts + cum)
    ranks = avg_ranks_per_unique[inv]
    sum_ranks_pos = float(ranks[y_sorted == 1].sum())
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ==============================================================================
# 2. HAM BOOTSTRAP 95% CI CHUAN (THEO DAC TA HI03)
# ==============================================================================
def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
    y_pred_tuned: np.ndarray = None,
) -> dict:
    """
    Lay mau co hoan lai n_boot lan tren tap Test (seed co dinh) de tinh 95% CI
    cho PR-AUC, ROC-AUC, F1 (nguong 0.50) va tuy chon F1 (nguong T*).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_pred_t = np.asarray(y_pred_tuned, dtype=np.int64) if y_pred_tuned is not None else None

    n = len(y_true)
    rng = np.random.RandomState(seed)

    pr_vals = []
    roc_vals = []
    f1_vals = []
    f1t_vals = []

    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        sb = y_score[idx]
        pb = y_pred[idx]
        pr_vals.append(calc_pr_auc(yb, sb))
        roc_vals.append(calc_roc_auc(yb, sb))
        f1_vals.append(calc_f1(yb, pb))
        if y_pred_t is not None:
            f1t_vals.append(calc_f1(yb, y_pred_t[idx]))

    def summarize(point_val, arr):
        arr = np.asarray(arr, dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {
            "point": float(point_val),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "ci_width": float(hi - lo),
            "boot_mean": float(arr.mean()),
            "boot_std": float(arr.std(ddof=1)),
        }

    out = {
        "n_valid_boot": len(pr_vals),
        "PR_AUC": summarize(calc_pr_auc(y_true, y_score), pr_vals),
        "ROC_AUC": summarize(calc_roc_auc(y_true, y_score), roc_vals),
        "F1_050": summarize(calc_f1(y_true, y_pred), f1_vals),
    }
    if y_pred_t is not None:
        out["F1_Tstar"] = summarize(calc_f1(y_true, y_pred_t), f1t_vals)
    return out


# ==============================================================================
# 3. KIEM DINH MCNEMAR'S TEST (EXACT BINOMIAL + CHI-SQUARE EDWARDS)
# ==============================================================================
def exact_binomial_two_sided_half(k: int, n: int) -> float:
    """Tinh p-value hai phia chinh xac cua phan phoi nhi thuc Bin(n, 0.5) (an toan voi n lon)."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    if n <= 900:
        tail = sum(math.comb(n, i) for i in range(m + 1))
        p_one = math.ldexp(tail, -n)
        return float(min(1.0, 2.0 * p_one))
    # Dung log-sum-exp voi lgamma de khong bao gio tran float khi n > 900
    log_n_fact = math.lgamma(n + 1)
    n_log2 = n * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n_log2
        for i in range(m + 1)
    ]
    max_lt = max(log_terms)
    log_p_one = max_lt + math.log(sum(math.exp(lt - max_lt) for lt in log_terms))
    return float(min(1.0, 2.0 * math.exp(log_p_one)))


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """
    Kiem dinh McNemar 2x2 giua Mo hinh A (chuan doi chieu) va Mo hinh B (ung vien).
    - n11: ca A va B deu doan dung
    - n10 (b): A dung, B sai
    - n01 (c): A sai, B dung
    - n00: ca A va B deu doan sai
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    corr_a = np.asarray(pred_a, dtype=np.int64) == y_true
    corr_b = np.asarray(pred_b, dtype=np.int64) == y_true

    n11 = int(np.sum(corr_a & corr_b))
    n10 = int(np.sum(corr_a & (~corr_b)))   # b: A dung, B sai
    n01 = int(np.sum((~corr_a) & corr_b))   # c: A sai, B dung
    n00 = int(np.sum((~corr_a) & (~corr_b)))

    assert n11 + n10 + n01 + n00 == len(y_true)
    discordant = n10 + n01

    if HAS_STATSMODELS:
        table = [[n11, n10], [n01, n00]]
        res_exact = _sm_mcnemar(table, exact=True)
        p_exact = float(res_exact.pvalue)
        if discordant > 0:
            res_chi2 = _sm_mcnemar(table, exact=False, correction=True)
            chi2_stat = float(res_chi2.statistic)
            p_chi2 = float(res_chi2.pvalue)
        else:
            chi2_stat, p_chi2 = 0.0, 1.0
    else:
        p_exact = exact_binomial_two_sided_half(n10, discordant)
        if discordant > 0:
            num = max(0.0, abs(n10 - n01) - 1.0)
            chi2_stat = float((num ** 2) / discordant)
            # P(Chi2_df=1 >= x) = erfc(sqrt(x / 2))
            p_chi2 = float(math.erfc(math.sqrt(chi2_stat / 2.0)))
        else:
            chi2_stat, p_chi2 = 0.0, 1.0

    # Khuyen nghi thong ke: dung p_exact khi b+c < 25, nhung p_exact luon hop le cho moi b+c
    primary_method = "exact" if discordant < 25 else "chi2_edwards"
    p_primary = p_exact if discordant < 25 else p_chi2

    return {
        "n11_both_correct": n11,
        "n10_A_correct_B_wrong": n10,
        "n01_A_wrong_B_correct": n01,
        "n00_both_wrong": n00,
        "discordant_b_plus_c": discordant,
        "net_gain_B_minus_A": n01 - n10,
        "chi2_edwards": chi2_stat,
        "p_value_chi2": p_chi2,
        "p_value_exact": p_exact,
        "primary_method": primary_method,
        "p_value_primary": p_primary,
        "significant_005": bool(p_primary < ALPHA_SIG),
    }


# ==============================================================================
# 4. KIEM DINH PAIRED BOOTSTRAP TEST (DELTA F1, DELTA PR-AUC, DELTA ROC-AUC)
# ==============================================================================
def paired_bootstrap_test(
    y_true: np.ndarray,
    score_a: np.ndarray,
    pred05_a: np.ndarray,
    predT_a: np.ndarray,
    score_b: np.ndarray,
    pred05_b: np.ndarray,
    predT_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = RANDOM_STATE,
) -> dict:
    """
    Paired Bootstrap Test (n_boot=1,000, seed=42) tinh hieu so Delta = Metric(B) - Metric(A)
    tren cung cac mau tai lay mau (paired resamples).
    Tinh 95% CI cua Delta va p-value hai phia (ca Percentile-sign lan Shift-null).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)
    rng = np.random.RandomState(seed)

    obs = {
        "PR_AUC": calc_pr_auc(y_true, score_b) - calc_pr_auc(y_true, score_a),
        "ROC_AUC": calc_roc_auc(y_true, score_b) - calc_roc_auc(y_true, score_a),
        "F1_050": calc_f1(y_true, pred05_b) - calc_f1(y_true, pred05_a),
        "F1_Tstar": calc_f1(y_true, predT_b) - calc_f1(y_true, predT_a),
    }

    deltas = {k: [] for k in obs}
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        deltas["PR_AUC"].append(calc_pr_auc(yb, score_b[idx]) - calc_pr_auc(yb, score_a[idx]))
        deltas["ROC_AUC"].append(calc_roc_auc(yb, score_b[idx]) - calc_roc_auc(yb, score_a[idx]))
        deltas["F1_050"].append(calc_f1(yb, pred05_b[idx]) - calc_f1(yb, pred05_a[idx]))
        deltas["F1_Tstar"].append(calc_f1(yb, predT_b[idx]) - calc_f1(yb, predT_a[idx]))

    out = {}
    for metric, d_list in deltas.items():
        arr = np.asarray(d_list, dtype=np.float64)
        B = len(arr)
        d_obs = float(obs[metric])
        lo, hi = np.percentile(arr, [2.5, 97.5])
        # 1) Two-sided p-value (percentile sign test, +1 smoothing trành p=0 tuyet doi)
        p_le_0 = (1.0 + np.sum(arr <= 0.0)) / (B + 1.0)
        p_ge_0 = (1.0 + np.sum(arr >= 0.0)) / (B + 1.0)
        p_two_sided = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
        # 2) Two-sided shift-null bootstrap p-value (Efron & Tibshirani / Berg-Kirkpatrick)
        centered = arr - arr.mean()
        p_shift = float((1.0 + np.sum(np.abs(centered) >= abs(d_obs))) / (B + 1.0))

        out[metric] = {
            "delta_obs": d_obs,
            "ci_low": float(lo),
            "ci_high": float(hi),
            "boot_std": float(arr.std(ddof=1)),
            "p_value_two_sided": p_two_sided,
            "p_value_shift": p_shift,
            "ci_excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
            "significant_005": bool(p_two_sided < ALPHA_SIG),
        }
    return out


# ==============================================================================
# 5. VE BIEU DO ERROR BAR 300 DPI (PHUC VU BAO CAO FINAL & SLIDE)
# ==============================================================================
def plot_bootstrap_ci_chart(ci_df: pd.DataFrame, out_path: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    })

    short_names = {
        "b1_majority": "B1: Majority Class",
        "b21_tfidf": "B2.1: TF-IDF + LR",
        "b22_w2v": "B2.2: Word2Vec + LR",
        "b23_bert": "B2.3: BERT MiniLM + LR (Ref)",
        "b3_network": "B3: Network-only (15D) + LR",
        "fusion_raw_concat": "F0: Raw Concat + LR",
        "fusion_early_l2": "F1: Block-L2 Early + LR",
        "fusion_late_alpha": "F2: Late Fusion (a=0.05)",
        "nl_lgb_bert": "LGBM: BERT-only",
        "nl_lgb_net": "LGBM: Network-only",
        "nl_lgb_comb": "LGBM: Combined",
        "ext_b1_parent_bert": "Ext B1: BERT + Parent",
        "ext_b2_parent_bert_net": "Ext B2: BERT + Parent + Net",
    }

    family_colors = {
        "b1_majority": "#7f8c8d",
        "b21_tfidf": "#3498db",
        "b22_w2v": "#3498db",
        "b23_bert": "#1f4e79",
        "b3_network": "#95a5a6",
        "fusion_raw_concat": "#e67e22",
        "fusion_early_l2": "#e67e22",
        "fusion_late_alpha": "#d35400",
        "nl_lgb_bert": "#8e44ad",
        "nl_lgb_net": "#9b59b6",
        "nl_lgb_comb": "#6c3483",
        "ext_b1_parent_bert": "#27ae60",
        "ext_b2_parent_bert_net": "#1e8449",
    }

    df_plot = ci_df.copy().iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    labels = [short_names.get(k, k) for k in df_plot["Key"]]
    colors = [family_colors.get(k, "#2c3e50") for k in df_plot["Key"]]

    bert_row = ci_df[ci_df["Key"] == "b23_bert"].iloc[0]
    maj_pr = ci_df[ci_df["Key"] == "b1_majority"].iloc[0]["PR_AUC"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), sharey=True)

    # --- Panel A: Test PR-AUC with 95% CI ---
    ax = axes[0]
    x = df_plot["PR_AUC"].values
    err_lo = x - df_plot["PR_AUC_CI_low"].values
    err_hi = df_plot["PR_AUC_CI_high"].values - x
    for i in range(len(df_plot)):
        ax.errorbar(
            x[i], y_pos[i], xerr=[[err_lo[i]], [err_hi[i]]],
            fmt="o", color=colors[i], ecolor=colors[i], elinewidth=1.8, capsize=3.5, markersize=6,
        )
        ax.text(
            df_plot["PR_AUC_CI_high"].values[i] + 0.008, y_pos[i],
            f"{x[i]:.4f} [{df_plot['PR_AUC_CI_low'].values[i]:.3f}, {df_plot['PR_AUC_CI_high'].values[i]:.3f}]",
            va="center", fontsize=8.0, color="#222222",
        )
    ax.axvline(bert_row["PR_AUC"], color="#1f4e79", linestyle="--", linewidth=1.2, alpha=0.8, label=f"BERT-only ({bert_row['PR_AUC']:.4f})")
    ax.axvline(maj_pr, color="#7f8c8d", linestyle=":", linewidth=1.2, alpha=0.9, label=f"Majority floor ({maj_pr:.4f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.12, 0.63)
    ax.set_ylim(-0.85, len(df_plot) - 0.35)
    ax.set_xlabel("Test PR-AUC (95% Bootstrap CI, n = 1,000)")
    ax.set_title("(a) Test PR-AUC với Khoảng tin cậy 95% CI", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.95)

    # --- Panel B: Test F1@0.50 & F1@T* with 95% CI ---
    ax = axes[1]
    offset = 0.16
    x05 = df_plot["F1_050"].values
    e05_lo = x05 - df_plot["F1_050_CI_low"].values
    e05_hi = df_plot["F1_050_CI_high"].values - x05

    xt = df_plot["F1_Tstar"].values
    et_lo = xt - df_plot["F1_Tstar_CI_low"].values
    et_hi = df_plot["F1_Tstar_CI_high"].values - xt

    for i in range(len(df_plot)):
        ax.errorbar(
            x05[i], y_pos[i] + offset, xerr=[[e05_lo[i]], [e05_hi[i]]],
            fmt="o", color=colors[i], ecolor=colors[i], elinewidth=1.6, capsize=3.0, markersize=5.2,
            label="F1 @ T = 0.50" if i == 0 else None,
        )
        ax.errorbar(
            xt[i], y_pos[i] - offset, xerr=[[et_lo[i]], [et_hi[i]]],
            fmt="s", color=colors[i], markerfacecolor="white", markeredgewidth=1.5,
            ecolor=colors[i], elinewidth=1.2, capsize=2.8, markersize=5.0, alpha=0.85,
            label="F1 @ Val T*" if i == 0 else None,
        )
        max_hi = max(df_plot["F1_050_CI_high"].values[i], df_plot["F1_Tstar_CI_high"].values[i])
        ax.text(
            max_hi + 0.009, y_pos[i],
            f"{x05[i]:.4f} / {xt[i]:.4f}",
            va="center", fontsize=8.0, color="#222222",
        )
    ax.axvline(bert_row["F1_050"], color="#1f4e79", linestyle="--", linewidth=1.2, alpha=0.8, label=f"BERT F1@0.50 ({bert_row['F1_050']:.4f})")
    ax.set_xlim(-0.02, 0.59)
    ax.set_xlabel("Test F1-score (95% Bootstrap CI, n = 1,000)")
    ax.set_title("(b) Test F1@0.50 (tròn) & F1@Val T* (vuông rỗng) với 95% CI", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.95)

    legend_elements = [
        Patch(facecolor="#1f4e79", label="BERT-only (Mốc đối chiếu)"),
        Patch(facecolor="#3498db", label="Text Baselines (TF-IDF, W2V)"),
        Patch(facecolor="#95a5a6", label="Majority / Network-only"),
        Patch(facecolor="#e67e22", label="Linear Fusion (F0, F1, F2)"),
        Patch(facecolor="#8e44ad", label="Non-linear Control (LightGBM)"),
        Patch(facecolor="#27ae60", label="Text-on-Graph Ext (B1, B2)"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", ncol=3, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("HI03: Khoảng tin cậy Bootstrap 95% CI trên tập Test (N = 5,307 | n_boot = 1,000 | seed = 42)", fontsize=12.5, fontweight="bold", y=1.04)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired_delta_chart(paired_df: pd.DataFrame, out_path: Path):
    sub = paired_df[paired_df["Ref_Key"] == "b23_bert"].copy()
    keep_order = [
        "fusion_raw_concat",
        "fusion_early_l2",
        "fusion_late_alpha",
        "ext_b1_parent_bert",
        "ext_b2_parent_bert_net",
        "b21_tfidf",
        "b22_w2v",
        "b3_network",
    ]
    sub = sub[sub["Cand_Key"].isin(keep_order)].copy()
    sub["order"] = sub["Cand_Key"].map({k: i for i, k in enumerate(keep_order)})
    sub = sub.sort_values("order", ascending=False).reset_index(drop=True)

    label_map = {
        "fusion_raw_concat": "F0: Raw Concat vs BERT",
        "fusion_early_l2": "F1: Block-L2 Early vs BERT",
        "fusion_late_alpha": "F2: Late Fusion (a=0.05) vs BERT",
        "ext_b1_parent_bert": "Ext B1: BERT+Parent vs BERT",
        "ext_b2_parent_bert_net": "Ext B2: BERT+Parent+Net vs BERT",
        "b21_tfidf": "B2.1: TF-IDF vs BERT",
        "b22_w2v": "B2.2: Word2Vec vs BERT",
        "b3_network": "B3: Network-only vs BERT",
    }

    # Chi ve nhom Fusion & Extension (zoom sat quanh 0 de nhin cuc ro!)
    focus_keys = [
        "fusion_raw_concat",
        "fusion_early_l2",
        "fusion_late_alpha",
        "ext_b1_parent_bert",
        "ext_b2_parent_bert_net",
    ]
    sub_f = sub[sub["Cand_Key"].isin(focus_keys)].copy().reset_index(drop=True)
    y_pos = np.arange(len(sub_f))
    ylabels = [label_map[k] for k in sub_f["Cand_Key"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), sharey=True)

    for ax, metric, title in [
        (axes[0], "PR_AUC", "(a) Hiệu số ΔPR-AUC = Ứng viên − BERT (95% CI)"),
        (axes[1], "F1_050", "(b) Hiệu số ΔF1@0.50 = Ứng viên − BERT (95% CI)"),
    ]:
        d = sub_f[f"Delta_{metric}"].values
        lo = sub_f[f"Delta_{metric}_CI_low"].values
        hi = sub_f[f"Delta_{metric}_CI_high"].values
        pv = sub_f[f"p_{metric}_two_sided"].values
        sig = sub_f[f"sig_{metric}_005"].values

        ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.3, label="Không khác biệt (Δ = 0)")
        for i in range(len(sub_f)):
            col = "#1e8449" if (sig[i] and d[i] > 0) else ("#c0392b" if (sig[i] and d[i] < 0) else "#34495e")
            ax.errorbar(
                d[i], y_pos[i], xerr=[[d[i] - lo[i]], [hi[i] - d[i]]],
                fmt="D" if sig[i] else "o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5,
            )
            tag = "sig" if sig[i] else "n.s."
            ax.text(
                hi[i] + 0.0008, y_pos[i],
                f"{d[i]:+.4f} (p={pv[i]:.3f}, {tag})",
                va="center", fontsize=8.5, color=col, fontweight="bold" if sig[i] else "normal",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabels)
        span = max(abs(lo.min()), abs(hi.max()))
        ax.set_xlim(-span * 1.45, span * 2.55)
        ax.set_ylim(-0.75, len(sub_f) - 0.35)
        ax.set_xlabel(f"Δ {metric} (Paired Bootstrap 95% CI)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    fig.suptitle("HI03: Paired Bootstrap Test so sánh Kết hợp & Mở rộng với BERT-only (n_boot = 1,000 | seed = 42)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 6. CHAY TOAN BO PIPELINE HI03
# ==============================================================================
def main(repo_root=None):
    repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    art_in = repo_root / "artifacts_gd1_gd2"
    art_out = repo_root / "artifacts_gd3_hi03"
    fig_out = repo_root / "figures"
    art_out.mkdir(parents=True, exist_ok=True)
    fig_out.mkdir(parents=True, exist_ok=True)

    df_te = pd.read_csv(art_in / "master_test_predictions.csv")
    df_sum = pd.read_csv(art_in / "master_results_summary.csv")
    with open(art_in / "fairness_audit_report.json", encoding="utf-8") as fh:
        audit = json.load(fh)

    y_true = df_te["label"].values.astype(np.int64)
    print(f"[HI03] Loaded Test predictions: N = {len(y_true):,} (Toxic = {y_true.sum():,}, {y_true.mean()*100:.2f}%)")
    print(f"[HI03] Backend check -> sklearn={HAS_SKLEARN}, statsmodels={HAS_STATSMODELS} (exact verified fallback active)")

    # --------------------------------------------------------------------------
    # A. BOOTSTRAP 95% CI CHO TOAN BO 13 MO HINH
    # --------------------------------------------------------------------------
    ci_rows = []
    for _, row in df_sum.iterrows():
        k = row["Key"]
        name = row["Model"]
        prob = df_te[f"prob_{k}"].values
        pred05 = df_te[f"pred05_{k}"].values
        predT = df_te[f"predT_{k}"].values

        res = bootstrap_ci(y_true, prob, pred05, n_boot=N_BOOT, seed=RANDOM_STATE, y_pred_tuned=predT)
        # Kiem tra khop 100% voi master_results_summary.csv
        assert abs(round(res["PR_AUC"]["point"], 4) - round(float(row["Test_PR_AUC"]), 4)) <= 1e-4, f"PR-AUC mismatch at {k}"
        assert abs(round(res["ROC_AUC"]["point"], 4) - round(float(row["Test_ROC_AUC"]), 4)) <= 1e-4, f"ROC-AUC mismatch at {k}"
        assert abs(round(res["F1_050"]["point"], 4) - round(float(row["F1@0.50"]), 4)) <= 1e-4, f"F1@0.50 mismatch at {k}"
        assert abs(round(res["F1_Tstar"]["point"], 4) - round(float(row["F1@T*"]), 4)) <= 1e-4, f"F1@T* mismatch at {k}"

        ci_rows.append({
            "Key": k,
            "Model": name,
            "Val_T*": float(row["Val_T*"]),
            "PR_AUC": round(res["PR_AUC"]["point"], 4),
            "PR_AUC_CI_low": round(res["PR_AUC"]["ci_low"], 4),
            "PR_AUC_CI_high": round(res["PR_AUC"]["ci_high"], 4),
            "PR_AUC_SD": round(res["PR_AUC"]["boot_std"], 4),
            "ROC_AUC": round(res["ROC_AUC"]["point"], 4),
            "ROC_AUC_CI_low": round(res["ROC_AUC"]["ci_low"], 4),
            "ROC_AUC_CI_high": round(res["ROC_AUC"]["ci_high"], 4),
            "ROC_AUC_SD": round(res["ROC_AUC"]["boot_std"], 4),
            "F1_050": round(res["F1_050"]["point"], 4),
            "F1_050_CI_low": round(res["F1_050"]["ci_low"], 4),
            "F1_050_CI_high": round(res["F1_050"]["ci_high"], 4),
            "F1_050_SD": round(res["F1_050"]["boot_std"], 4),
            "F1_Tstar": round(res["F1_Tstar"]["point"], 4),
            "F1_Tstar_CI_low": round(res["F1_Tstar"]["ci_low"], 4),
            "F1_Tstar_CI_high": round(res["F1_Tstar"]["ci_high"], 4),
            "F1_Tstar_SD": round(res["F1_Tstar"]["boot_std"], 4),
        })

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(art_out / "hi03_bootstrap_95ci_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== BANG 1: BOOTSTRAP 95% CI (n_boot=1,000, seed=42) ===")
    print(ci_df[["Key", "PR_AUC", "PR_AUC_CI_low", "PR_AUC_CI_high", "F1_050", "F1_050_CI_low", "F1_050_CI_high", "F1_Tstar"]].to_string(index=False))

    # --------------------------------------------------------------------------
    # B. MCNEMAR'S TEST & PAIRED BOOTSTRAP TEST
    # --------------------------------------------------------------------------
    model_names = dict(zip(df_sum["Key"], df_sum["Model"]))
    comparison_pairs = [
        # Nhom chinh (RQ3 / H3): BERT-only vs cac co che Linear Fusion
        ("H3_Linear_Fusion", "b23_bert", "fusion_raw_concat"),
        ("H3_Linear_Fusion", "b23_bert", "fusion_early_l2"),
        ("H3_Linear_Fusion", "b23_bert", "fusion_late_alpha"),
        # Nhom doi chung phi tuyen (RQ3 / H3): LightGBM BERT-only vs Combined
        ("H3_Nonlinear_Control", "nl_lgb_bert", "nl_lgb_comb"),
        # Nhom mo rong Text-on-Graph (Huong B): BERT-only vs Parent Context
        ("Ext_Text_on_Graph", "b23_bert", "ext_b1_parent_bert"),
        ("Ext_Text_on_Graph", "b23_bert", "ext_b2_parent_bert_net"),
        ("Ext_Text_on_Graph", "ext_b1_parent_bert", "ext_b2_parent_bert_net"),
        # Nhom doi chieu Baselines (RQ1 / H1 & RQ2 / H2)
        ("H1_Language_vs_Baselines", "b23_bert", "b21_tfidf"),
        ("H1_Language_vs_Baselines", "b23_bert", "b22_w2v"),
        ("H1_H2_BERT_vs_Network", "b23_bert", "b3_network"),
        ("H1_Linear_vs_LGBM", "b23_bert", "nl_lgb_bert"),
    ]

    mcnemar_rows = []
    paired_rows = []

    for group, ref_k, cand_k in comparison_pairs:
        # 1) McNemar tai ca 2 nguong T=0.50 va T*
        for regime, prefix in [("T=0.50", "pred05_"), ("Val_T*", "predT_")]:
            mc = mcnemar_test(y_true, df_te[prefix + ref_k].values, df_te[prefix + cand_k].values)
            mcnemar_rows.append({
                "Group": group,
                "Regime": regime,
                "Ref_Key": ref_k,
                "Cand_Key": cand_k,
                "Ref_Model": model_names[ref_k],
                "Cand_Model": model_names[cand_k],
                "n11": mc["n11_both_correct"],
                "n10_RefOK_CandErr": mc["n10_A_correct_B_wrong"],
                "n01_RefErr_CandOK": mc["n01_A_wrong_B_correct"],
                "n00": mc["n00_both_wrong"],
                "Discordant_b_plus_c": mc["discordant_b_plus_c"],
                "Net_Correct_Gain": mc["net_gain_B_minus_A"],
                "Chi2_Edwards": round(mc["chi2_edwards"], 4),
                "p_chi2": round(mc["p_value_chi2"], 6),
                "p_exact": round(mc["p_value_exact"], 6),
                "Primary_Method": mc["primary_method"],
                "p_primary": round(mc["p_value_primary"], 6),
                "Significant_005": mc["significant_005"],
            })

        # 2) Paired Bootstrap (n_boot=1000, seed=42)
        pb = paired_bootstrap_test(
            y_true,
            df_te[f"prob_{ref_k}"].values, df_te[f"pred05_{ref_k}"].values, df_te[f"predT_{ref_k}"].values,
            df_te[f"prob_{cand_k}"].values, df_te[f"pred05_{cand_k}"].values, df_te[f"predT_{cand_k}"].values,
            n_boot=N_BOOT, seed=RANDOM_STATE,
        )
        rec = {
            "Group": group,
            "Ref_Key": ref_k,
            "Cand_Key": cand_k,
            "Ref_Model": model_names[ref_k],
            "Cand_Model": model_names[cand_k],
        }
        for m in ["PR_AUC", "ROC_AUC", "F1_050", "F1_Tstar"]:
            rec[f"Delta_{m}"] = round(pb[m]["delta_obs"], 4)
            rec[f"Delta_{m}_CI_low"] = round(pb[m]["ci_low"], 4)
            rec[f"Delta_{m}_CI_high"] = round(pb[m]["ci_high"], 4)
            rec[f"p_{m}_two_sided"] = round(pb[m]["p_value_two_sided"], 4)
            rec[f"p_{m}_shift"] = round(pb[m]["p_value_shift"], 4)
            rec[f"sig_{m}_005"] = pb[m]["significant_005"]
        paired_rows.append(rec)

    mc_df = pd.DataFrame(mcnemar_rows)
    pb_df = pd.DataFrame(paired_rows)
    mc_df.to_csv(art_out / "hi03_mcnemar_test_results.csv", index=False, encoding="utf-8-sig")
    pb_df.to_csv(art_out / "hi03_paired_bootstrap_results.csv", index=False, encoding="utf-8-sig")

    print("\n=== BANG 2: MCNEMAR'S TEST (T=0.50 & Val T*) ===")
    print(mc_df[["Regime", "Ref_Key", "Cand_Key", "n10_RefOK_CandErr", "n01_RefErr_CandOK", "Net_Correct_Gain", "Chi2_Edwards", "p_exact", "p_chi2", "Significant_005"]].to_string(index=False))

    print("\n=== BANG 3: PAIRED BOOTSTRAP TEST (Cand - Ref | n_boot=1,000, seed=42) ===")
    print(pb_df[[
        "Ref_Key", "Cand_Key",
        "Delta_PR_AUC", "Delta_PR_AUC_CI_low", "Delta_PR_AUC_CI_high", "p_PR_AUC_two_sided", "sig_PR_AUC_005",
        "Delta_F1_050", "Delta_F1_050_CI_low", "Delta_F1_050_CI_high", "p_F1_050_two_sided", "sig_F1_050_005",
        "Delta_F1_Tstar", "p_F1_Tstar_two_sided"
    ]].to_string(index=False))

    # --------------------------------------------------------------------------
    # C. VE BIEU DO 300 DPI & LUU JSON AUDIT
    # --------------------------------------------------------------------------
    fig1 = fig_out / "hi03_bootstrap_95ci_all_models.png"
    fig2 = fig_out / "hi03_paired_delta_ci_vs_bert.png"
    plot_bootstrap_ci_chart(ci_df, fig1)
    plot_paired_delta_chart(pb_df, fig2)

    def rel_posix(p: Path) -> str:
        return p.resolve().relative_to(repo_root.resolve()).as_posix()

    audit_out = {
        "task": "HI03",
        "test_samples": int(len(y_true)),
        "test_positive": int(y_true.sum()),
        "n_boot": N_BOOT,
        "random_state": RANDOM_STATE,
        "alpha": ALPHA_SIG,
        "models_evaluated": int(len(ci_df)),
        "comparisons_evaluated": int(len(pb_df)),
        "exact_match_with_master_summary": True,
        "outputs": {
            "bootstrap_ci_csv": rel_posix(art_out / "hi03_bootstrap_95ci_summary.csv"),
            "mcnemar_csv": rel_posix(art_out / "hi03_mcnemar_test_results.csv"),
            "paired_bootstrap_csv": rel_posix(art_out / "hi03_paired_bootstrap_results.csv"),
            "figure_ci_all_models": rel_posix(fig1),
            "figure_paired_delta": rel_posix(fig2),
        },
    }
    with open(art_out / "hi03_statistical_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit_out, fh, indent=2, ensure_ascii=False)

    print(
        f"\n[DONE] Da xuat toan bo ket qua HI03 (duong dan tuong doi):\n"
        f"  - {rel_posix(art_out)}/\n"
        f"  - {rel_posix(fig1)}\n"
        f"  - {rel_posix(fig2)}"
    )


if __name__ == "__main__":
    main()
