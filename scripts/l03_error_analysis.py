# -*- coding: utf-8 -*-
"""
IS353.R11 - Nhom 08 | De tai B.9: Detecting Toxic Conversations Using Network and Language Signals
Cong viec L03 (Giai doan 3): Error Analysis 4 chieu (BERT-only vs Combined) & Phan tich mau hoi thoai.

Chuc nang:
1. Phan tich chuyen doi 4 chieu (FN->TP, TP->FN, FP->TN, TN->FP) cho 6 cap mo hinh o ca 2 chuan nguong
   (T = 0.50 va Val T*) kem kiem chung khop tuyet doi 100% Confusion Matrix trong master_results_summary.csv.
2. Thong ke ho so 15 dac trung mang & do dich xac suat theo 4 nhom chuyen doi (Late Fusion & Block-L2 Early Fusion).
3. Trich xuat toan bo mau dao nhan cua Late Fusion (9 mau @0.50, 14 mau @T*) va Block-L2 Early Fusion (157 mau @0.50).
4. Trich xuat & kiem chung 12 vi du hoi thoai thuc te tieu bieu (3 mau x 4 nhom) tu tap Test.
5. Lap danh sach conversation_id tieu bieu ban giao cho Hung lam Demo (H05).
6. Xuat du lieu CSV/JSON vao artifacts_gd3_l03/ va 2 bieu do 300 DPI vao figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import error_analysis_utils as eau


COMPARISON_PAIRS = [
    ("H3_Linear_Main", "b23_bert", "fusion_late_alpha", "F2: Late Fusion (alpha=0.05) vs BERT-only"),
    ("H3_Linear_Feature", "b23_bert", "fusion_early_l2", "F1: Block-L2 Early Fusion (lambda=0.25) vs BERT-only"),
    ("H3_Linear_MidtermRef", "b23_bert", "fusion_raw_concat", "F0: Raw Concatenation vs BERT-only"),
    ("H3_Nonlinear_Control", "nl_lgb_bert", "nl_lgb_comb", "LightGBM Combined vs LightGBM BERT-only"),
    ("Ext_Text_on_Graph", "b23_bert", "ext_b1_parent_bert", "Ext B1: BERT + Parent Context vs BERT-only"),
    ("Ext_Text_on_Graph", "b23_bert", "ext_b2_parent_bert_net", "Ext B2: BERT + Parent + 15 Net vs BERT-only"),
]

CURATED_12_SPECS = [
    # --- Nhom 1: FN -> TP (Mang sua dung loi bo sot cua BERT) ---
    (
        "cad_24555",
        "FN->TP",
        "Cong kich nhom thieu so khuyet tat voi bien the tu thoa ma trong nhanh tranh luan sau (depth=4, recip=1, nU=77); tin hieu mang day xac suat tu 0.4521 len 0.5040.",
    ),
    (
        "cad_22708",
        "FN->TP",
        "Cham biem ca nhan an y ('virtue signaling phony') khien BERT phan van sat nguong (0.4998); Block-L2 day len 0.5373 va day cung la ca FN->TP duy nhat cua Late Fusion @0.50.",
    ),
    (
        "cad_22784",
        "FN->TP",
        "Binh luan ngan lach chinh ta ('*super reatard') tra loi cau cha mang tinh cong kich o depth=3 (nU=20); BERT cham 0.4798 nhung cau truc nhanh sau keo len 0.5020.",
    ),
    # --- Nhom 2: TP -> FN (Mang lam roi mau dung cua BERT) ---
    (
        "cad_20644",
        "TP->FN",
        "Bai goc (root=1, depth=0) chui boi nang ne ('FUCK YOU! CUNT!') ma BERT bat rat ro (0.6060), nhung thread nho (nU=4, dom=0.50) khien pNet=0.3254 keo tut xuong 0.4884.",
    ),
    (
        "cad_27432",
        "TP->FN",
        "Bai goc (root=1, depth=0) chua tu miet thi dong tinh nam ('fags') duoc BERT bat 0.5197, nhung vi tri root voi dominance=0.286 keo giam -0.0907 xuong 0.4289.",
    ),
    (
        "cad_20605",
        "TP->FN",
        "Bai goc (root=1, depth=0) miet thi nguoi benh tam than ('loony') trong thread nho (nU=6, nS=2, dom=0.667); BERT dung 0.5742 nhung bi keo tut manh nhat (-0.1504) xuong 0.4237.",
    ),
    # --- Nhom 3: FP -> TN (Mang giup go bao dong gia cua BERT) ---
    (
        "cad_26558",
        "FP->TN",
        "Tieu de trung tinh ('Alex Jones on Trial | What's Wrong with Zionism?') chua tu khoa nhay cam khien BERT nham (0.5689); dac trung root it nguoi (nU=3) keo xuong 0.4462.",
    ),
    (
        "cad_26910",
        "FP->TN",
        "Tieu de thao luan lich su/chinh tri ('...about anti-semitism') khien BERT nhay cam qua muc (0.5202); vi tri root (nU=3, dom=0.667) keo xuong 0.3877, go bao dong gia.",
    ),
    (
        "cad_260",
        "FP->TN",
        "Bai phan tich dai trung tinh ve Freemasonry chua tu 'Lucifer', 'occult', 'corrupt' khien BERT cham 0.6162; vi tri root (nU=8, nS=5) keo xuong 0.4919.",
    ),
    # --- Nhom 4: TN -> FP (Mang tao bao dong gia moi) ---
    (
        "cad_10736",
        "TN->FP",
        "Binh luan tranh luan ly le trung tinh ve dinh nghia khung bo trong chuoi doi thoai sau (depth=4, recip=1, nU=44); BERT dung (0.4305) nhung nhanh sau day len 0.5047.",
    ),
    (
        "cad_16059",
        "TN->FP",
        "Binh luan hoi van quan diem trong thread dong nguoi (depth=4, in=4, out=6, nU=83, nS=31); BERT dung (0.4653) nhung mat do tuong tac day len 0.5254.",
    ),
    (
        "cad_7324",
        "TN->FP",
        "Binh luan dua cot vo hai ve con meo ('Imagining a cat saying Yikes... Good meme.'); BERT dung (0.4909) nhung nam trong thread dong nguoi (nU=43, nS=38) nen bi day len 0.5441.",
    ),
]

DEMO_CONVERSATION_SPECS = [
    (3, "Hoi thoai tham chieu RQ2 (Conv 3)", "r/conspiracy - Thao luan lanh manh dong nguoi nhung Network-only bao dong nham (de nghi trong SNA Experiment Guide)."),
    (4, "Hoi thoai tham chieu RQ2 (Conv 4)", "r/TumblrInAction - Cum hoi thoai co nhieu tuong tac nong va binh luan doc hai (de nghi trong SNA Experiment Guide)."),
    (1123, "FN -> TP (Mang cuu loi BERT)", "Chua mau cad_24555 (depth=4, recip=1, nU=77): tranh luan gay gat giup Block-L2 sua dung loi bo sot cua BERT."),
    (618, "FN -> TP (Late & Early Fusion)", "Chua mau cad_22708: ca FN->TP duy nhat cua Late Fusion (alpha=0.05) @0.50 va cung chuyen dung o Block-L2."),
    (815, "TP -> FN (Mang lam roi mau dung)", "Chua mau cad_20644 (root=1, nU=4): chui boi rat nang nhung thread nho khien dac trung mang keo tụt xac suat xuong duoi 0.50."),
    (564, "FP -> TN (Mang go bao dong gia)", "Chua mau cad_26558 (root=1, nU=3): tieu de trung tinh chua tu khoa nhay cam duoc Block-L2 keo xuong TN."),
    (735, "TN -> FP (Tranh luan sau vo hai)", "Chua mau cad_10736 (depth=4, recip=1, nU=44): tranh luan lanh manh ve dinh nghia khung bo bi nhanh mang day nham thanh doc hai."),
    (1071, "TN -> FP (Thread dong nguoi)", "Chua mau cad_16059 (depth=4, nU=83, nS=31): hoi van quan diem trong thread dong nguoi bi mat do tuong tac day thanh FP."),
]


def build_demo_handoff_table(df_test: pd.DataFrame) -> pd.DataFrame:
    """Tao bang danh sach conversation_id tieu bieu ban giao cho Hung lam Demo (H05)."""
    rows: list[dict[str, object]] = []
    for cid, role, rationale in DEMO_CONVERSATION_SPECS:
        sub = df_test[df_test["conversation_id"] == cid]
        if sub.empty:
            raise AssertionError(f"conversation_id={cid} khong ton tai trong tap Test.")
        rows.append(
            {
                "conversation_id": int(cid),
                "Demo_Role": role,
                "Subreddit": str(sub["subreddit"].iloc[0]),
                "Total_Utterances": int(len(sub)),
                "Unique_Speakers": int(sub["speaker"].nunique()),
                "Toxic_Count": int(sub["label"].sum()),
                "Toxic_Rate_Pct": round(float(sub["label"].mean() * 100.0), 2),
                "Max_Reply_Depth": int(sub["net_reply_tree_depth"].max()),
                "BERT_Mean_Prob": round(float(sub["prob_b23_bert"].mean()), 4),
                "Net_Mean_Prob": round(float(sub["prob_b3_network"].mean()), 4),
                "EarlyL2_Mean_Prob": round(float(sub["prob_fusion_early_l2"].mean()), 4),
                "LateFusion_Mean_Prob": round(float(sub["prob_fusion_late_alpha"].mean()), 4),
                "Rationale_for_Demo": rationale,
            }
        )
    return pd.DataFrame(rows)


def main(repo_root: Path | str | None = None) -> None:
    repo_root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parent.parent
    )
    art_out = repo_root / "artifacts_gd3_l03"
    fig_out = repo_root / "figures"
    art_out.mkdir(parents=True, exist_ok=True)
    fig_out.mkdir(parents=True, exist_ok=True)

    df_test, df_sum = eau.load_test_predictions_with_metadata(repo_root)
    sum_by_key = df_sum.set_index("Key")
    y_true = df_test["label"].values

    print(
        f"[L03] Loaded Test predictions + CAD metadata: N = {len(df_test):,} "
        f"(Toxic = {int(y_true.sum()):,}, {y_true.mean() * 100:.2f}%)"
    )

    # --------------------------------------------------------------------------
    # 1. BANG TRANSITION MATRIX 4 CHIEU (6 CAP x 2 CHE DO NGUONG = 12 DONG)
    # --------------------------------------------------------------------------
    trans_rows: list[dict[str, object]] = []
    for group, ref_k, cand_k, desc in COMPARISON_PAIRS:
        for regime_label, prefix in [("T=0.50", "pred05_"), ("Val_T*", "predT_")]:
            res = eau.classify_4way_transitions(
                y_true=y_true,
                pred_ref=df_test[f"{prefix}{ref_k}"].values,
                pred_cand=df_test[f"{prefix}{cand_k}"].values,
                ref_summary_row=sum_by_key.loc[ref_k],
                cand_summary_row=sum_by_key.loc[cand_k],
                regime_label=regime_label,
                ref_key=ref_k,
                cand_key=cand_k,
            )
            row = {
                "Group": group,
                "Regime": regime_label,
                "Ref_Key": ref_k,
                "Cand_Key": cand_k,
                "Comparison": desc,
                "Ref_T": 0.50 if regime_label == "T=0.50" else float(sum_by_key.loc[ref_k, "Val_T*"]),
                "Cand_T": 0.50 if regime_label == "T=0.50" else float(sum_by_key.loc[cand_k, "Val_T*"]),
            }
            for k, v in res.items():
                if isinstance(v, float):
                    row[k] = round(v, 4)
                else:
                    row[k] = v
            trans_rows.append(row)

    trans_df = pd.DataFrame(trans_rows)
    trans_csv = art_out / "l03_transition_matrix_summary.csv"
    trans_df.to_csv(trans_csv, index=False, encoding="utf-8-sig")

    print("\n=== BANG 1: TRANSITION MATRIX 4 CHIEU (KHOP 100% CONFUSION MATRIX) ===")
    print(
        trans_df[
            [
                "Regime",
                "Ref_Key",
                "Cand_Key",
                "FN_to_TP",
                "TP_to_FN",
                "Delta_TP",
                "FP_to_TN",
                "TN_to_FP",
                "Delta_FP",
                "Total_Changed",
                "Delta_P",
                "Delta_R",
                "Delta_F1",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------------------
    # 2. HO SO DAC TRUNG MANG THEO 4 NHOM CHUYEN DOI (EARLY L2 & LATE FUSION)
    # --------------------------------------------------------------------------
    profile_parts = [
        eau.profile_quadrant_network_features(df_test, "b23_bert", "fusion_early_l2", "T=0.50", "pred05_"),
        eau.profile_quadrant_network_features(df_test, "b23_bert", "fusion_early_l2", "Val_T*", "predT_"),
        eau.profile_quadrant_network_features(df_test, "b23_bert", "fusion_late_alpha", "T=0.50", "pred05_"),
        eau.profile_quadrant_network_features(df_test, "b23_bert", "fusion_late_alpha", "Val_T*", "predT_"),
    ]
    profile_df = pd.concat(profile_parts, ignore_index=True)
    profile_csv = art_out / "l03_quadrant_network_profile.csv"
    profile_df.to_csv(profile_csv, index=False, encoding="utf-8-sig")

    print("\n=== BANG 2: HO SO CAU TRUC MANG CUA BLOCK-L2 EARLY FUSION (T=0.50) ===")
    p_view = profile_df[
        (profile_df["Regime"] == "T=0.50")
        & (profile_df["Cand_Key"] == "fusion_early_l2")
        & (profile_df["Is_Flip"])
    ][
        [
            "Quadrant",
            "Count",
            "prob_ref_mean",
            "prob_net_mean",
            "prob_cand_mean",
            "delta_prob_mean",
            "net_is_root_comment_mean",
            "net_reply_tree_depth_mean",
            "net_conv_total_utterances_mean",
            "net_speaker_dominance_mean",
        ]
    ]
    print(p_view.to_string(index=False))

    # --------------------------------------------------------------------------
    # 3. TRICH XUAT TOAN BO MAU DAO NHAN (LATE FUSION & BLOCK-L2 EARLY FUSION)
    # --------------------------------------------------------------------------
    late_flips_05 = eau.extract_all_flips(df_test, "b23_bert", "fusion_late_alpha", "T=0.50", "pred05_")
    late_flips_T = eau.extract_all_flips(df_test, "b23_bert", "fusion_late_alpha", "Val_T*", "predT_")
    assert len(late_flips_05) == 9, f"Ky vong 9 ca dao nhan Late Fusion @0.50, nhan {len(late_flips_05)}"
    assert len(late_flips_T) == 14, f"Ky vong 14 ca dao nhan Late Fusion @T*, nhan {len(late_flips_T)}"
    late_flips_df = pd.concat([late_flips_05, late_flips_T], ignore_index=True)
    late_flips_csv = art_out / "l03_all_flips_late_fusion.csv"
    late_flips_df.to_csv(late_flips_csv, index=False, encoding="utf-8-sig")

    early_flips_df = eau.extract_all_flips(df_test, "b23_bert", "fusion_early_l2", "T=0.50", "pred05_")
    assert len(early_flips_df) == 157, f"Ky vong 157 ca dao nhan Early L2 @0.50, nhan {len(early_flips_df)}"
    early_flips_csv = art_out / "l03_all_flips_early_l2.csv"
    early_flips_df.to_csv(early_flips_csv, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 4. 12 VI DU HOI THOAI THUC TE TIEU BIEU (3 MAU x 4 NHOM)
    # --------------------------------------------------------------------------
    curated_df = eau.extract_curated_examples(
        df_test,
        CURATED_12_SPECS,
        ref_key="b23_bert",
        cand_key="fusion_early_l2",
        regime_prefix="pred05_",
    )
    assert len(curated_df) == 12
    curated_csv = art_out / "l03_curated_12_examples_early_l2.csv"
    curated_df.to_csv(curated_csv, index=False, encoding="utf-8-sig")

    print("\n=== BANG 3: 12 VI DU HOI THOAI THUC TE DA KIEM CHUNG (BLOCK-L2 @ T=0.50) ===")
    print(
        curated_df[
            [
                "Quadrant",
                "conversation_id",
                "utt_id",
                "subreddit",
                "primary_label_raw",
                "prob_BERT",
                "prob_Network",
                "prob_Combined",
                "delta_prob",
                "is_root_comment",
                "reply_tree_depth",
                "conv_total_utterances",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------------------
    # 5. BAN GIAO DANH SACH CONVERSATION_ID CHO HUNG LAM DEMO (H05)
    # --------------------------------------------------------------------------
    demo_df = build_demo_handoff_table(df_test)
    demo_csv = art_out / "l03_demo_conversations_handoff.csv"
    demo_df.to_csv(demo_csv, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # 6. VE 2 BIEU DO CHUAN 300 DPI & LUU AUDIT JSON
    # --------------------------------------------------------------------------
    fig1 = fig_out / "l03_4way_transition_comparison.png"
    fig2 = fig_out / "l03_quadrant_structural_bias.png"
    eau.plot_4way_transition_comparison(trans_df, fig1)
    eau.plot_quadrant_structural_bias(df_test, profile_df, fig2)

    def rel_posix(p: Path) -> str:
        return p.resolve().relative_to(repo_root).as_posix()

    audit = {
        "task": "L03",
        "phase": "GD3",
        "author": "Lamdv1504",
        "test_samples": int(len(df_test)),
        "test_positive": int(y_true.sum()),
        "test_conversations": int(df_test["conversation_id"].nunique()),
        "comparisons_evaluated": int(len(trans_df)),
        "all_confusion_matrices_exact_match": True,
        "late_fusion_flips_t050": int(len(late_flips_05)),
        "late_fusion_flips_tstar": int(len(late_flips_T)),
        "early_l2_flips_t050": int(len(early_flips_df)),
        "curated_examples_count": int(len(curated_df)),
        "demo_conversations_handoff_count": int(len(demo_df)),
        "outputs": {
            "transition_matrix_csv": rel_posix(trans_csv),
            "quadrant_network_profile_csv": rel_posix(profile_csv),
            "late_fusion_all_flips_csv": rel_posix(late_flips_csv),
            "early_l2_all_flips_csv": rel_posix(early_flips_csv),
            "curated_12_examples_csv": rel_posix(curated_csv),
            "demo_handoff_csv": rel_posix(demo_csv),
            "figure_transition_comparison": rel_posix(fig1),
            "figure_structural_bias": rel_posix(fig2),
        },
    }
    audit_json = art_out / "l03_error_analysis_audit.json"
    with open(audit_json, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)

    print(
        "\n[DONE] Da xuat toan bo ket qua L03 (duong dan tuong doi):\n"
        f"  - {rel_posix(art_out)}/\n"
        f"  - {rel_posix(fig1)}\n"
        f"  - {rel_posix(fig2)}"
    )


if __name__ == "__main__":
    main()
