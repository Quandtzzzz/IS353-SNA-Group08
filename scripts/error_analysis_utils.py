# -*- coding: utf-8 -*-
"""
IS353.R11 - Nhom 08 | De tai B.9: Detecting Toxic Conversations Using Network and Language Signals
Module tien ich cho Cong viec L03 (Giai doan 3): Error Analysis 4 chieu (BERT-only vs Combined).

Cung cap cac ham chuan hoa va kiem chung toan hoc:
- load_test_predictions_with_metadata(): Nap tap Test chuan hoa + sieu du lieu CAD (0 ro ri split).
- classify_4way_transitions(): Phan tich 4 nhom bien doi (FN->TP, TP->FN, FP->TN, TN->FP),
  tinh Delta_TP, Delta_FP, Delta_P, Delta_R, Delta_F1 va kiem chung khop 100% Confusion Matrix.
- profile_quadrant_network_features(): Thong ke dac trung mang & do dich xac suat theo nhom.
- extract_all_flips(): Trich xuat toan bo mau dao nhan kem ngu canh cha va chi so mang.
- extract_curated_examples(): Trich xuat va kiem chung bo vi du hoi thoai tieu bieu tu tap Test.
- plot_4way_transition_comparison(), plot_quadrant_structural_bias(): Xuat 2 bieu do 300 DPI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NETWORK_PROFILE_COLS = [
    "net_is_root_comment",
    "net_reply_tree_depth",
    "net_speaker_in_degree_unw",
    "net_speaker_out_degree_unw",
    "net_speaker_degree_ratio",
    "net_speaker_pagerank",
    "net_pair_reply_count",
    "net_is_reciprocal",
    "net_dyadic_intensity",
    "net_conv_total_utterances",
    "net_conv_total_speakers",
    "net_speaker_dominance",
]

QUADRANT_ORDER = ["FN->TP", "TP->FN", "FP->TN", "TN->FP"]
ALL_CELLS_ORDER = [
    "FN->TP",
    "TP->FN",
    "FP->TN",
    "TN->FP",
    "TP->TP",
    "FN->FN",
    "TN->TN",
    "FP->FP",
]


def normalize_whitespace(text: object, max_len: int | None = None) -> str:
    """Chuan hoa khoang trang/xuong dong de hien thi gon trong bang CSV/Markdown."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    cleaned = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    if max_len is not None and len(cleaned) > max_len:
        return cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _build_parent_text_map(df_test: pd.DataFrame) -> dict[str, str]:
    """Xay dung bang tra cuu msg_id -> text chi trong pham vi tap Test (0 ro ri split)."""
    msg_groups: dict[str, list[str]] = {}
    for msg_id, txt in zip(df_test["msg_id"].astype(str), df_test["text"]):
        norm_txt = normalize_whitespace(txt)
        if not norm_txt:
            continue
        bucket = msg_groups.setdefault(msg_id, [])
        if norm_txt not in bucket:
            bucket.append(norm_txt)

    msg_text_map: dict[str, str] = {}
    for msg_id, parts in msg_groups.items():
        # Neu mot post co ca title va body cung msg_id, uu tien ghep ngan (title) truoc dai (body)
        parts_sorted = sorted(parts, key=len) if len(parts) > 1 else parts
        msg_text_map[msg_id] = " | ".join(parts_sorted)
    return msg_text_map


def load_test_predictions_with_metadata(
    repo_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Nap artifacts_gd1_gd2/master_test_predictions.csv & master_results_summary.csv,
    join bo sung subreddit/Context/Target tu data/cad.csv theo utt_id == meta.id
    va gan ngu canh tin nhan cha (parent_text) trong cung tap Test.
    """
    art_dir = repo_root / "artifacts_gd1_gd2"
    df_test = pd.read_csv(art_dir / "master_test_predictions.csv")
    df_sum = pd.read_csv(art_dir / "master_results_summary.csv")

    if len(df_test) != 5307:
        raise AssertionError(f"Ky vong 5,307 mau Test, nhung nhan {len(df_test)}")
    if int(df_test["label"].sum()) != 900:
        raise AssertionError(f"Ky vong 900 mau Toxic, nhung nhan {int(df_test['label'].sum())}")
    if df_test["utt_id"].nunique() != len(df_test):
        raise AssertionError("utt_id trong master_test_predictions.csv khong duy nhat 100%.")

    numeric_check_cols = [
        c
        for c in df_test.columns
        if c == "label" or c.startswith(("net_", "prob_", "pred05_", "predT_"))
    ]
    null_count = int(df_test[numeric_check_cols].isna().sum().sum())
    if null_count != 0:
        raise AssertionError(f"Phat hien {null_count} gia tri NaN trong cac cot so/du doan.")

    cad_meta = pd.read_csv(
        repo_root / "data" / "cad.csv",
        usecols=[
            "meta.id",
            "meta.info_subreddit",
            "meta.annotation_Context",
            "meta.annotation_Target",
        ],
    )
    if cad_meta["meta.id"].nunique() != len(cad_meta):
        raise AssertionError("meta.id trong data/cad.csv khong duy nhat.")
    if not df_test["utt_id"].isin(cad_meta["meta.id"]).all():
        raise AssertionError("Co utt_id trong tap Test khong khop voi data/cad.csv.")

    cad_meta = cad_meta.rename(
        columns={
            "meta.id": "utt_id",
            "meta.info_subreddit": "subreddit",
            "meta.annotation_Context": "annotation_Context",
            "meta.annotation_Target": "annotation_Target",
        }
    )
    df_merged = df_test.merge(cad_meta, on="utt_id", how="left", validate="one_to_one")
    if len(df_merged) != len(df_test):
        raise AssertionError("So dong bi thay doi sau khi join sieu du lieu CAD.")

    for col in ["subreddit", "annotation_Context", "annotation_Target"]:
        df_merged[col] = df_merged[col].fillna("N/A").astype(str)

    msg_text_map = _build_parent_text_map(df_merged)
    parent_texts: list[str] = []
    for is_root, reply_to in zip(df_merged["net_is_root_comment"], df_merged["reply_to"]):
        if int(is_root) == 1 or pd.isna(reply_to) or str(reply_to).strip() == "":
            parent_texts.append("<ROOT>")
        else:
            parent_texts.append(
                msg_text_map.get(str(reply_to).strip(), "<PARENT_UNAVAILABLE_IN_TEST>")
            )
    df_merged["parent_text"] = parent_texts

    return df_merged, df_sum


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Tinh Confusion Matrix (TN, FP, FN, TP) va P, R, F1, Acc chinh xac."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    acc = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "Accuracy": acc,
    }


def assign_transition_labels(
    y_true: np.ndarray,
    pred_ref: np.ndarray,
    pred_cand: np.ndarray,
) -> np.ndarray:
    """Gan nhan tung mau vao 1 trong 8 o chuyen doi (4 o dao nhan + 4 o giu nguyen)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_ref = np.asarray(pred_ref, dtype=np.int64)
    pred_cand = np.asarray(pred_cand, dtype=np.int64)

    labels = np.empty(len(y_true), dtype=object)
    labels[(y_true == 1) & (pred_ref == 0) & (pred_cand == 1)] = "FN->TP"
    labels[(y_true == 1) & (pred_ref == 1) & (pred_cand == 0)] = "TP->FN"
    labels[(y_true == 0) & (pred_ref == 1) & (pred_cand == 0)] = "FP->TN"
    labels[(y_true == 0) & (pred_ref == 0) & (pred_cand == 1)] = "TN->FP"
    labels[(y_true == 1) & (pred_ref == 1) & (pred_cand == 1)] = "TP->TP"
    labels[(y_true == 1) & (pred_ref == 0) & (pred_cand == 0)] = "FN->FN"
    labels[(y_true == 0) & (pred_ref == 0) & (pred_cand == 0)] = "TN->TN"
    labels[(y_true == 0) & (pred_ref == 1) & (pred_cand == 1)] = "FP->FP"
    return labels


def _verify_against_summary(
    summary_row: pd.Series,
    metrics: dict[str, float | int],
    regime_label: str,
    model_key: str,
) -> None:
    """Kiem tra Confusion Matrix va F1 khop tuyet doi voi master_results_summary.csv."""
    suffix = "@0.50" if regime_label == "T=0.50" else "@T*"
    for cm_col in ["TN", "FP", "FN", "TP"]:
        expected = int(summary_row[f"{cm_col}{suffix}"])
        actual = int(metrics[cm_col])
        if actual != expected:
            raise AssertionError(
                f"Lech {cm_col}{suffix} cho {model_key}: tinh duoc {actual} vs summary {expected}"
            )
    expected_f1 = round(float(summary_row[f"F1{suffix}"]), 4)
    actual_f1 = round(float(metrics["F1"]), 4)
    if abs(actual_f1 - expected_f1) > 1e-4:
        raise AssertionError(
            f"Lech F1{suffix} cho {model_key}: tinh duoc {actual_f1:.4f} vs summary {expected_f1:.4f}"
        )


def classify_4way_transitions(
    y_true: np.ndarray,
    pred_ref: np.ndarray,
    pred_cand: np.ndarray,
    ref_summary_row: pd.Series | None = None,
    cand_summary_row: pd.Series | None = None,
    regime_label: str = "T=0.50",
    ref_key: str = "ref",
    cand_key: str = "cand",
) -> dict[str, float | int | bool]:
    """
    Thuc hien Error Analysis 4 chieu va kiem chung toan hoc khop 100% Confusion Matrix.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_ref = np.asarray(pred_ref, dtype=np.int64)
    pred_cand = np.asarray(pred_cand, dtype=np.int64)
    n = len(y_true)

    cells = assign_transition_labels(y_true, pred_ref, pred_cand)
    counts = {cell: int(np.sum(cells == cell)) for cell in ALL_CELLS_ORDER}

    if sum(counts.values()) != n:
        raise AssertionError(f"Tong 8 o chuyen doi ({sum(counts.values())}) != N ({n}).")

    m_ref = compute_binary_metrics(y_true, pred_ref)
    m_cand = compute_binary_metrics(y_true, pred_cand)

    # Bat buoc khop tung o cua Confusion Matrix Ref & Cand
    assert m_ref["TP"] == counts["TP->TP"] + counts["TP->FN"]
    assert m_ref["FN"] == counts["FN->FN"] + counts["FN->TP"]
    assert m_ref["TN"] == counts["TN->TN"] + counts["TN->FP"]
    assert m_ref["FP"] == counts["FP->FP"] + counts["FP->TN"]

    assert m_cand["TP"] == counts["TP->TP"] + counts["FN->TP"]
    assert m_cand["FN"] == counts["FN->FN"] + counts["TP->FN"]
    assert m_cand["TN"] == counts["TN->TN"] + counts["FP->TN"]
    assert m_cand["FP"] == counts["FP->FP"] + counts["TN->FP"]

    delta_tp = counts["FN->TP"] - counts["TP->FN"]
    delta_fp = counts["TN->FP"] - counts["FP->TN"]
    assert (m_cand["TP"] - m_ref["TP"]) == delta_tp
    assert (m_cand["FP"] - m_ref["FP"]) == delta_fp

    if ref_summary_row is not None:
        _verify_against_summary(ref_summary_row, m_ref, regime_label, ref_key)
    if cand_summary_row is not None:
        _verify_against_summary(cand_summary_row, m_cand, regime_label, cand_key)

    total_changed = counts["FN->TP"] + counts["TP->FN"] + counts["FP->TN"] + counts["TN->FP"]
    net_correct_gain = (counts["FN->TP"] + counts["FP->TN"]) - (
        counts["TP->FN"] + counts["TN->FP"]
    )
    assert ((m_cand["TP"] + m_cand["TN"]) - (m_ref["TP"] + m_ref["TN"])) == net_correct_gain

    return {
        "N": n,
        "FN_to_TP": counts["FN->TP"],
        "TP_to_FN": counts["TP->FN"],
        "FP_to_TN": counts["FP->TN"],
        "TN_to_FP": counts["TN->FP"],
        "TP_to_TP": counts["TP->TP"],
        "FN_to_FN": counts["FN->FN"],
        "TN_to_TN": counts["TN->TN"],
        "FP_to_FP": counts["FP->FP"],
        "FN_to_TP_pct_test": counts["FN->TP"] / n * 100.0,
        "TP_to_FN_pct_test": counts["TP->FN"] / n * 100.0,
        "FP_to_TN_pct_test": counts["FP->TN"] / n * 100.0,
        "TN_to_FP_pct_test": counts["TN->FP"] / n * 100.0,
        "Total_Changed": total_changed,
        "Changed_Pct_Test": total_changed / n * 100.0,
        "Delta_TP": delta_tp,
        "Delta_FP": delta_fp,
        "Net_Correct_Gain": net_correct_gain,
        "Ref_TN": m_ref["TN"],
        "Ref_FP": m_ref["FP"],
        "Ref_FN": m_ref["FN"],
        "Ref_TP": m_ref["TP"],
        "Cand_TN": m_cand["TN"],
        "Cand_FP": m_cand["FP"],
        "Cand_FN": m_cand["FN"],
        "Cand_TP": m_cand["TP"],
        "Ref_P": m_ref["Precision"],
        "Ref_R": m_ref["Recall"],
        "Ref_F1": m_ref["F1"],
        "Ref_Acc": m_ref["Accuracy"],
        "Cand_P": m_cand["Precision"],
        "Cand_R": m_cand["Recall"],
        "Cand_F1": m_cand["F1"],
        "Cand_Acc": m_cand["Accuracy"],
        "Delta_P": m_cand["Precision"] - m_ref["Precision"],
        "Delta_R": m_cand["Recall"] - m_ref["Recall"],
        "Delta_F1": m_cand["F1"] - m_ref["F1"],
        "Delta_Acc": m_cand["Accuracy"] - m_ref["Accuracy"],
        "CM_Verified_Exact": True,
    }


def profile_quadrant_network_features(
    df: pd.DataFrame,
    ref_key: str,
    cand_key: str,
    regime_label: str,
    regime_prefix: str = "pred05_",
) -> pd.DataFrame:
    """Thong ke ho so dac trung mang va muc dich chuyen xac suat theo tung nhom chuyen doi."""
    work = df.copy()
    work["quadrant"] = assign_transition_labels(
        work["label"].values,
        work[f"{regime_prefix}{ref_key}"].values,
        work[f"{regime_prefix}{cand_key}"].values,
    )
    work["prob_ref"] = work[f"prob_{ref_key}"]
    work["prob_cand"] = work[f"prob_{cand_key}"]
    work["delta_prob"] = work["prob_cand"] - work["prob_ref"]

    rows: list[dict[str, object]] = []
    for q in ALL_CELLS_ORDER:
        sub = work[work["quadrant"] == q]
        n_q = len(sub)
        rec: dict[str, object] = {
            "Regime": regime_label,
            "Ref_Key": ref_key,
            "Cand_Key": cand_key,
            "Quadrant": q,
            "Is_Flip": q in QUADRANT_ORDER,
            "Count": n_q,
            "Pct_Test": round(n_q / len(work) * 100.0, 2),
        }
        if n_q > 0:
            rec["prob_ref_mean"] = round(float(sub["prob_ref"].mean()), 4)
            rec["prob_net_mean"] = round(float(sub["prob_b3_network"].mean()), 4)
            rec["prob_cand_mean"] = round(float(sub["prob_cand"].mean()), 4)
            rec["delta_prob_mean"] = round(float(sub["delta_prob"].mean()), 4)
            rec["delta_prob_median"] = round(float(sub["delta_prob"].median()), 4)
            for col in NETWORK_PROFILE_COLS:
                rec[f"{col}_mean"] = round(float(sub[col].mean()), 4)
                rec[f"{col}_median"] = round(float(sub[col].median()), 4)
            for lbl in [
                "IdentityDirectedAbuse",
                "PersonDirectedAbuse",
                "AffiliationDirectedAbuse",
                "Neutral",
                "CounterSpeech",
                "Slur",
            ]:
                rec[f"cnt_{lbl}"] = int((sub["primary_label_raw"] == lbl).sum())
        else:
            rec["prob_ref_mean"] = np.nan
            rec["prob_net_mean"] = np.nan
            rec["prob_cand_mean"] = np.nan
            rec["delta_prob_mean"] = np.nan
            rec["delta_prob_median"] = np.nan
            for col in NETWORK_PROFILE_COLS:
                rec[f"{col}_mean"] = np.nan
                rec[f"{col}_median"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def extract_all_flips(
    df: pd.DataFrame,
    ref_key: str,
    cand_key: str,
    regime_label: str,
    regime_prefix: str,
) -> pd.DataFrame:
    """Trich xuat toan bo cac mau dao nhan giua ref_key va cand_key kem ngu canh va chi so mang."""
    quads = assign_transition_labels(
        df["label"].values,
        df[f"{regime_prefix}{ref_key}"].values,
        df[f"{regime_prefix}{cand_key}"].values,
    )
    mask = np.isin(quads, QUADRANT_ORDER)
    sub = df[mask].copy()
    sub["Regime"] = regime_label
    sub["Ref_Key"] = ref_key
    sub["Cand_Key"] = cand_key
    sub["Quadrant"] = quads[mask]
    sub["prob_ref"] = sub[f"prob_{ref_key}"]
    sub["prob_cand"] = sub[f"prob_{cand_key}"]
    sub["delta_prob"] = sub["prob_cand"] - sub["prob_ref"]
    sub["abs_delta_prob"] = sub["delta_prob"].abs()
    sub["text_clean_display"] = sub["text"].map(normalize_whitespace)
    sub["parent_text_display"] = sub["parent_text"].map(
        lambda s: normalize_whitespace(s, max_len=240)
    )

    cols = [
        "Regime",
        "Ref_Key",
        "Cand_Key",
        "Quadrant",
        "conversation_id",
        "utt_id",
        "msg_id",
        "speaker",
        "reply_to",
        "subreddit",
        "primary_label_raw",
        "label",
        "annotation_Context",
        "annotation_Target",
        "prob_ref",
        "prob_b3_network",
        "prob_cand",
        "delta_prob",
        "abs_delta_prob",
        *NETWORK_PROFILE_COLS,
        "text_clean_display",
        "parent_text_display",
    ]
    quad_rank = {q: i for i, q in enumerate(QUADRANT_ORDER)}
    sub["_qrank"] = sub["Quadrant"].map(quad_rank)
    sub = sub.sort_values(["_qrank", "abs_delta_prob"], ascending=[True, False]).drop(
        columns=["_qrank"]
    )
    return sub[cols].reset_index(drop=True)


def extract_curated_examples(
    df: pd.DataFrame,
    curated_specs: Iterable[tuple[str, str, str]],
    ref_key: str = "b23_bert",
    cand_key: str = "fusion_early_l2",
    regime_prefix: str = "pred05_",
) -> pd.DataFrame:
    """
    Trich xuat va kiem chung bo vi du hoi thoai tieu bieu tu tap Test.
    curated_specs: danh sach (utt_id, expected_quadrant, analyst_note).
    """
    quads = assign_transition_labels(
        df["label"].values,
        df[f"{regime_prefix}{ref_key}"].values,
        df[f"{regime_prefix}{cand_key}"].values,
    )
    df_indexed = df.copy()
    df_indexed["Quadrant"] = quads
    df_indexed = df_indexed.set_index("utt_id", drop=False)

    rows: list[dict[str, object]] = []
    for utt_id, expected_quad, analyst_note in curated_specs:
        if utt_id not in df_indexed.index:
            raise AssertionError(f"Khong tim thay utt_id '{utt_id}' trong tap Test.")
        r = df_indexed.loc[utt_id]
        actual_quad = str(r["Quadrant"])
        if actual_quad != expected_quad:
            raise AssertionError(
                f"Mau {utt_id} thuoc nhom '{actual_quad}', khong khop ky vong '{expected_quad}'."
            )
        prob_ref = float(r[f"prob_{ref_key}"])
        prob_cand = float(r[f"prob_{cand_key}"])
        rows.append(
            {
                "Quadrant": actual_quad,
                "conversation_id": int(r["conversation_id"]),
                "utt_id": str(r["utt_id"]),
                "msg_id": str(r["msg_id"]),
                "speaker": str(r["speaker"]),
                "reply_to": "" if pd.isna(r["reply_to"]) else str(r["reply_to"]),
                "subreddit": str(r["subreddit"]),
                "primary_label_raw": str(r["primary_label_raw"]),
                "label": int(r["label"]),
                "annotation_Context": str(r["annotation_Context"]),
                "annotation_Target": str(r["annotation_Target"]),
                "prob_BERT": round(prob_ref, 4),
                "prob_Network": round(float(r["prob_b3_network"]), 4),
                "prob_Combined": round(prob_cand, 4),
                "delta_prob": round(prob_cand - prob_ref, 4),
                "prob_LateFusion": round(float(r["prob_fusion_late_alpha"]), 4),
                "in_degree_unw": int(r["net_speaker_in_degree_unw"]),
                "out_degree_unw": int(r["net_speaker_out_degree_unw"]),
                "reply_tree_depth": int(r["net_reply_tree_depth"]),
                "is_root_comment": int(r["net_is_root_comment"]),
                "is_reciprocal": int(r["net_is_reciprocal"]),
                "dyadic_intensity": round(float(r["net_dyadic_intensity"]), 4),
                "conv_total_utterances": int(r["net_conv_total_utterances"]),
                "conv_total_speakers": int(r["net_conv_total_speakers"]),
                "speaker_dominance": round(float(r["net_speaker_dominance"]), 4),
                "text": normalize_whitespace(r["text"]),
                "parent_text": normalize_whitespace(r["parent_text"], max_len=240),
                "analyst_note": analyst_note,
            }
        )
    return pd.DataFrame(rows)


def plot_4way_transition_comparison(trans_df: pd.DataFrame, out_path: Path) -> None:
    """
    Ve bieu do 300 DPI tom tat chuyen doi 4 chieu & loi ich rong (Delta TP vs Delta FP)
    giua BERT-only va cac mo hinh Combined / Extension / LightGBM.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )

    pair_labels = {
        ("b23_bert", "fusion_late_alpha"): "F2: Late Fusion (a=0.05)",
        ("b23_bert", "fusion_early_l2"): "F1: Block-L2 Early (l=0.25)",
        ("b23_bert", "fusion_raw_concat"): "F0: Raw Concat",
        ("b23_bert", "ext_b1_parent_bert"): "Ext B1: BERT+Parent",
        ("b23_bert", "ext_b2_parent_bert_net"): "Ext B2: BERT+Parent+Net",
        ("nl_lgb_bert", "nl_lgb_comb"): "LGBM: Comb vs BERT",
    }

    sub05 = trans_df[trans_df["Regime"] == "T=0.50"].copy()
    sub05["PairLabel"] = [
        pair_labels.get((r, c), f"{c} vs {r}")
        for r, c in zip(sub05["Ref_Key"], sub05["Cand_Key"])
    ]
    subT = trans_df[trans_df["Regime"] == "Val_T*"].copy()
    subT["PairLabel"] = [
        pair_labels.get((r, c), f"{c} vs {r}")
        for r, c in zip(subT["Ref_Key"], subT["Cand_Key"])
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))

    # --- Panel (a): Grouped bar 4 quadrants at T=0.50 ---
    ax = axes[0]
    y_pos = np.arange(len(sub05))
    h = 0.19
    quad_styles = [
        ("FN_to_TP", "FN -> TP (Sửa lỗi bỏ sót, +TP)", "#1e8449"),
        ("TP_to_FN", "TP -> FN (Làm mất mẫu đúng, -TP)", "#c0392b"),
        ("FP_to_TN", "FP -> TN (Gỡ báo động giả, -FP)", "#2980b9"),
        ("TN_to_FP", "TN -> FP (Tạo báo động giả mới, +FP)", "#e67e22"),
    ]
    offsets = [1.5 * h, 0.5 * h, -0.5 * h, -1.5 * h]

    y_rev = y_pos[::-1]
    for (col, leg, color), off in zip(quad_styles, offsets):
        vals = sub05[col].values
        bars = ax.barh(y_rev + off, vals, height=h, color=color, alpha=0.90, label=leg)
        for bar, v in zip(bars, vals):
            ax.text(
                v + 2.0,
                bar.get_y() + bar.get_height() / 2,
                f"{int(v)}",
                va="center",
                fontsize=7.8,
                color="#222222",
            )

    ax.set_yticks(y_rev)
    ax.set_yticklabels(sub05["PairLabel"])
    ax.set_xlim(0, max(sub05[["FP_to_TN", "TN_to_FP", "TP_to_FN", "FN_to_TP"]].max()) * 1.18)
    ax.set_xlabel("Số mẫu chuyển đổi trạng thái trên tập Test (N = 5,307)")
    ax.set_title("(a) Phân rã 4 chiều chuyển đổi tại ngưỡng T = 0.50", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=8.0,
        framealpha=0.95,
    )

    # --- Panel (b): Net Delta TP vs Net Delta FP (both regimes) ---
    ax = axes[1]
    sub_all = pd.concat([sub05.assign(_reg="T=0.50"), subT.assign(_reg="Val T*")], ignore_index=True)
    y_b = np.arange(len(sub05))
    rev_b = y_b[::-1]

    for reg, off, alpha in [
        ("T=0.50", 0.17, 0.92),
        ("Val T*", -0.17, 0.78),
    ]:
        df_r = sub_all[sub_all["_reg"] == reg]
        dtp = df_r["Delta_TP"].values
        dfp = df_r["Delta_FP"].values
        df1 = df_r["Delta_F1"].values
        ax.barh(
            rev_b + off + 0.065,
            dtp,
            height=0.13,
            color="#1e8449" if reg == "T=0.50" else "#27ae60",
            alpha=alpha,
            label=f"ΔTP ({reg}): >0 tăng Recall",
        )
        ax.barh(
            rev_b + off - 0.065,
            dfp,
            height=0.13,
            color="#2980b9" if reg == "T=0.50" else "#5dade2",
            alpha=alpha,
            label=f"ΔFP ({reg}): <0 giảm báo động giả",
        )
        for y_coord, v_tp, v_fp, v_f1 in zip(rev_b, dtp, dfp, df1):
            x_right = max(v_tp, v_fp, 0) + 5
            ax.text(
                x_right,
                y_coord + off,
                f"[{reg}] ΔTP={v_tp:+d}, ΔFP={v_fp:+d} (ΔF1={v_f1:+.4f})",
                va="center",
                fontsize=7.6,
                color="#222222",
            )

    ax.axvline(0, color="#444444", linewidth=1.1, linestyle="-")
    ax.set_yticks(rev_b)
    ax.set_yticklabels([""] * len(rev_b))
    min_x = min(sub_all["Delta_TP"].min(), sub_all["Delta_FP"].min(), -30)
    max_x = max(sub_all["Delta_TP"].max(), sub_all["Delta_FP"].max(), 30)
    ax.set_xlim(min_x - 20, max_x + 215)
    ax.set_xlabel("Hiệu số lợi ích ròng (Số mẫu)")
    ax.set_title("(b) Đánh đổi lợi ích ròng ΔTP vs ΔFP (T=0.50 & Val T*)", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=7.8,
        framealpha=0.95,
    )

    fig.suptitle(
        "L03: Error Analysis 4 chiều giữa BERT-only và các mô hình Kết hợp / Mở rộng (Test N = 5,307)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_quadrant_structural_bias(
    df: pd.DataFrame,
    profile_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    Ve bieu do 300 DPI minh hoa co che Root/Small-Thread Downweight vs Deep/Crowded-Thread Upweight
    cua Block-L2 Early Fusion (lambda=0.25) so voi BERT-only tai T=0.50.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )

    sub_prof = profile_df[
        (profile_df["Regime"] == "T=0.50")
        & (profile_df["Cand_Key"] == "fusion_early_l2")
        & (profile_df["Quadrant"].isin(QUADRANT_ORDER))
    ].copy()
    order_map = {q: i for i, q in enumerate(QUADRANT_ORDER)}
    sub_prof["_ord"] = sub_prof["Quadrant"].map(order_map)
    sub_prof = sub_prof.sort_values("_ord").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    # --- Panel (a): Normalized structural indicators across the 4 flip quadrants ---
    ax = axes[0]
    q_labels = [
        f"{r['Quadrant']}\n(n={int(r['Count'])}, Δp={r['delta_prob_mean']:+.3f})"
        for _, r in sub_prof.iterrows()
    ]
    x = np.arange(len(sub_prof))
    w = 0.21

    root_pct = sub_prof["net_is_root_comment_mean"].values * 100.0
    depth_scaled = sub_prof["net_reply_tree_depth_mean"].values * 20.0
    conv_utt = sub_prof["net_conv_total_utterances_mean"].values
    dom_pct = sub_prof["net_speaker_dominance_mean"].values * 100.0

    b1 = ax.bar(x - 1.5 * w, root_pct, width=w, color="#8e44ad", label="% Root Comment (0–100%)")
    b2 = ax.bar(x - 0.5 * w, conv_utt, width=w, color="#2980b9", label="Quy mô hội thoại TB (nU)")
    b3 = ax.bar(x + 0.5 * w, depth_scaled, width=w, color="#16a085", label="Độ sâu nhánh TB (×20)")
    b4 = ax.bar(x + 1.5 * w, dom_pct, width=w, color="#d35400", label="Speaker Dominance TB (%)")

    for bars, raw_vals, fmt in [
        (b1, root_pct, "{:.1f}%"),
        (b2, conv_utt, "{:.1f}"),
        (b3, sub_prof["net_reply_tree_depth_mean"].values, "{:.2f}"),
        (b4, dom_pct, "{:.1f}%"),
    ]:
        for bar, rv in zip(bars, raw_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                fmt.format(rv),
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=8.8)
    ax.set_ylim(0, max(conv_utt.max(), root_pct.max(), depth_scaled.max()) * 1.24)
    ax.set_ylabel("Giá trị đặc trưng cấu trúc mạng")
    ax.set_title(
        "(a) Thiên lệch cấu trúc: Root ít người (kéo giảm p) vs Nhánh sâu đông người (đẩy tăng p)",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # --- Panel (b): Scatter prob_BERT vs prob_Early_L2 highlighting the 4 flip regions ---
    ax = axes[1]
    quads = assign_transition_labels(
        df["label"].values,
        df["pred05_b23_bert"].values,
        df["pred05_fusion_early_l2"].values,
    )
    p_bert = df["prob_b23_bert"].values
    p_early = df["prob_fusion_early_l2"].values

    same_mask = ~np.isin(quads, QUADRANT_ORDER)
    ax.scatter(
        p_bert[same_mask],
        p_early[same_mask],
        s=10,
        color="#bdc3c7",
        alpha=0.25,
        label=f"Giữ nguyên nhãn (n={int(same_mask.sum()):,})",
        rasterized=True,
    )
    flip_styles = [
        ("FN->TP", "#1e8449", "^", 48, "FN → TP: Mạng sửa lỗi BERT (n=14)"),
        ("TP->FN", "#c0392b", "v", 48, "TP → FN: Mạng làm rơi mẫu đúng (n=28)"),
        ("FP->TN", "#2980b9", "o", 38, "FP → TN: Mạng gỡ báo động giả (n=71)"),
        ("TN->FP", "#e67e22", "D", 38, "TN → FP: Mạng tạo báo động giả mới (n=44)"),
    ]
    for q, col, mk, sz, leg in flip_styles:
        m = quads == q
        ax.scatter(
            p_bert[m],
            p_early[m],
            s=sz,
            color=col,
            marker=mk,
            edgecolors="white",
            linewidths=0.5,
            alpha=0.92,
            label=leg,
            zorder=4,
        )

    ax.plot([0, 1], [0, 1], linestyle=":", color="#555555", linewidth=1.0, label="Đường chéo p_Comb = p_BERT")
    ax.axvline(0.50, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax.axhline(0.50, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax.set_xlim(0.32, 0.72)
    ax.set_ylim(0.32, 0.72)
    ax.set_xlabel("Xác suất dự đoán BERT-only (p_BERT)")
    ax.set_ylabel("Xác suất dự đoán Block-L2 Early Fusion (p_EarlyL2)")
    ax.set_title("(b) Vùng đảo nhãn quanh ngưỡng T = 0.50 (157 mẫu chuyển đổi)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.95)

    fig.suptitle(
        "L03: Giải mã cơ chế tác động của 15 đặc trưng mạng trong Block-L2 Early Fusion (λ = 0.25)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
