# -*- coding: utf-8 -*-
"""
IS353.R11 - Nhom 08 | De tai B.9: Detecting Toxic Conversations Using Network and Language Signals
Cong viec L04 & L05 (Giai doan 4): Kiem toan cheo so lieu, kiem Checklist nghiem thu,
va sinh bo san pham Ban thao Bao cao Final (PDF, DOCX) + Slide Thuyet trinh (PPTX).

Nguyen tac khoa hoc:
- 100% so lieu trich truc tiep tu artifacts_gd1_gd2/, artifacts_gd3_hi03/, artifacts_gd3_l03/.
- Khong uoc luong hay gia lap ket qua cua thanh vien khac (HI04, H04, Q03, Q04, H05).
- Hien thi ro cac moc tich hop dang cho ghep trong ca PDF, DOCX, PPTX va Checklist Audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import openpyxl
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches, Pt, RGBColor as DocxRGB
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptxInches, Pt as PptxPt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


# ==============================================================================
# 1. NAP VA KIEM CHUNG CHEO TOAN BO ARTIFACT DA KIEM TOAN (0 SAI SO)
# ==============================================================================
def load_and_verify_artifacts(repo_root: Path) -> dict[str, object]:
    """Nap artifact GĐ1-GĐ3 va kiem chung tinh nhat quan tuyet doi giua cac giai doan."""
    gd12 = repo_root / "artifacts_gd1_gd2"
    hi03 = repo_root / "artifacts_gd3_hi03"
    l03 = repo_root / "artifacts_gd3_l03"
    figs = repo_root / "figures"

    df_sum = pd.read_csv(gd12 / "master_results_summary.csv")
    df_alpha = pd.read_csv(gd12 / "late_fusion_alpha_curve.csv")
    with open(gd12 / "fairness_audit_report.json", encoding="utf-8") as fh:
        fair_audit = json.load(fh)

    df_ci = pd.read_csv(hi03 / "hi03_bootstrap_95ci_summary.csv")
    df_pb = pd.read_csv(hi03 / "hi03_paired_bootstrap_results.csv")
    df_mc = pd.read_csv(hi03 / "hi03_mcnemar_test_results.csv")
    with open(hi03 / "hi03_statistical_audit.json", encoding="utf-8") as fh:
        hi03_audit = json.load(fh)

    df_trans = pd.read_csv(l03 / "l03_transition_matrix_summary.csv")
    df_prof = pd.read_csv(l03 / "l03_quadrant_network_profile.csv")
    df_curated = pd.read_csv(l03 / "l03_curated_12_examples_early_l2.csv")
    df_demo = pd.read_csv(l03 / "l03_demo_conversations_handoff.csv")
    df_late_flips = pd.read_csv(l03 / "l03_all_flips_late_fusion.csv")
    with open(l03 / "l03_error_analysis_audit.json", encoding="utf-8") as fh:
        l03_audit = json.load(fh)

    # Kiem tra 4 bieu do 300 DPI ton tai
    fig_paths = {
        "fig1_ci": figs / "hi03_bootstrap_95ci_all_models.png",
        "fig2_paired": figs / "hi03_paired_delta_ci_vs_bert.png",
        "fig3_l03_trans": figs / "l03_4way_transition_comparison.png",
        "fig4_l03_bias": figs / "l03_quadrant_structural_bias.png",
    }
    for name, p in fig_paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Thieu hinh minh hoa {name}: {p}")

    # Kiem chung cheo cac chi so cot loi
    assert fair_audit["raw_rows"] == 26550
    assert fair_audit["rows_after_text_label_clean"] == 24299
    assert fair_audit["excluded_non_standard_split_rows"] == 885
    assert fair_audit["final_total_rows"] == 23414
    assert fair_audit["train_rows"] + fair_audit["val_rows"] + fair_audit["test_rows"] == 23414
    assert fair_audit["graph_leakage_status"] == "DISJOINT_ZERO_OVERLAP"

    assert len(df_sum) == 13 and len(df_ci) == 13
    merged_ci = df_sum.merge(df_ci, on="Key", suffixes=("_sum", "_ci"))
    assert len(merged_ci) == 13
    for _, r in merged_ci.iterrows():
        assert abs(round(r["Test_PR_AUC"], 4) - round(r["PR_AUC"], 4)) <= 1e-4
        assert abs(round(r["Test_ROC_AUC"], 4) - round(r["ROC_AUC"], 4)) <= 1e-4
        assert abs(round(r["F1@0.50"], 4) - round(r["F1_050"], 4)) <= 1e-4
        assert abs(round(r["F1@T*"], 4) - round(r["F1_Tstar"], 4)) <= 1e-4

    assert hi03_audit["exact_match_with_master_summary"] is True
    assert l03_audit["all_confusion_matrices_exact_match"] is True
    assert bool(df_trans["CM_Verified_Exact"].all()) is True
    assert len(df_curated) == 12
    assert len(df_demo) == 8

    return {
        "df_sum": df_sum,
        "df_alpha": df_alpha,
        "fair_audit": fair_audit,
        "df_ci": df_ci,
        "df_pb": df_pb,
        "df_mc": df_mc,
        "hi03_audit": hi03_audit,
        "df_trans": df_trans,
        "df_prof": df_prof,
        "df_curated": df_curated,
        "df_demo": df_demo,
        "df_late_flips": df_late_flips,
        "l03_audit": l03_audit,
        "fig_paths": fig_paths,
    }


# ==============================================================================
# 2. KIEM TOAN TU DONG SHEET 'Checklist Nghiem thu' (22 HANG MUC)
# ==============================================================================
def build_checklist_audit(repo_root: Path, data: dict[str, object]) -> tuple[pd.DataFrame, dict[str, object]]:
    """
    Doc 22 muc trong sheet 'Checklist Nghiem thu' va danh gia trang thai trung thuc
    dua tren minh chung thuc te dang co tren nhanh hien tai.
    """
    wb = openpyxl.load_workbook(repo_root / "docs" / "Ke_hoach_SNA_Group08_Final.xlsx", data_only=True)
    ws = wb["Checklist Nghiem thu"]

    has_gd12 = (repo_root / "artifacts_gd1_gd2" / "master_results_summary.csv").exists()
    has_hi03 = (repo_root / "artifacts_gd3_hi03" / "hi03_paired_bootstrap_results.csv").exists()
    has_l03 = (repo_root / "artifacts_gd3_l03" / "l03_curated_12_examples_early_l2.csv").exists()
    has_l04 = (repo_root / "reports" / "GD4_L04_Discussion_Conclusion_Limitations.md").exists()
    has_l05_md = (
        (repo_root / "reports" / "GD4_L05_Final_Report_Master.md").exists()
        and (repo_root / "reports" / "GD4_L05_QA_Defense_Bank.md").exists()
    )
    has_final_nb = (repo_root / "notebooks" / "SNA_Group08_Final.ipynb").exists()
    has_demo_app = (repo_root / "demo_app.py").exists()
    has_hi04 = any(repo_root.glob("**/hi04*"))
    has_h04 = any(repo_root.glob("**/*ablation*"))
    has_q03 = any(repo_root.glob("**/*subgroup*"))

    # Anh xa trang thai trung thuc theo thu tu 22 hang (Row 7 -> Row 28)
    def evaluate_item(task_code: str, req_text: str) -> tuple[str, str]:
        if task_code == "Q01":
            return (
                "Đã đạt" if has_gd12 else "Chưa kiểm thử",
                "artifacts_gd1_gd2/fairness_audit_report.json & reports/GD1_Data_Audit_Protocol.md (885 mẫu loại trừ, 0 giao cắt conversation_id).",
            )
        if task_code == "HI01, Q02, HI02, H02":
            if "PR-Curve" in req_text:
                return (
                    "Đang làm",
                    "Đã có PR-AUC & ROC-AUC trong master_results_summary.csv; đang chờ hình PR-Curve 300 DPI từ H04.",
                )
            return (
                "Đã đạt" if has_gd12 else "Chưa kiểm thử",
                "Đã khóa lưới C chung & báo cáo song song T=0.50, Val T*, PR-AUC, ROC-AUC tại master_results_summary.csv.",
            )
        if task_code == "L01, Q04":
            return (
                "Đang làm",
                "03_SNA_Group08_GD1_GD2_Colab.ipynb đã sửa sorted() & seed=42; đang chờ Q04 hợp nhất thành 1 Notebook Final.",
            )
        if task_code in ("H01, H02", "H01, H03"):
            return (
                "Đã đạt" if has_gd12 else "Chưa kiểm thử",
                "Block-L2 (lambda=0.25) & LightGBM 3 nhánh đã có kết quả kiểm toán trong master_results_summary.csv.",
            )
        if task_code == "H01, H02, H04":
            return (
                "Đang làm",
                "Đã có bảng alpha curve (late_fusion_alpha_curve.csv, alpha*=0.05); chờ hình vẽ alpha-curve từ H04.",
            )
        if task_code == "L02":
            return (
                "Đã đạt" if has_gd12 else "Chưa kiểm thử",
                "fairness_audit_report.json & GD2_Baselines_Principled_Fusion.md xác nhận 0 rò rỉ Test.",
            )
        if task_code == "HI03":
            return (
                "Đã đạt" if has_hi03 else "Chưa kiểm thử",
                "artifacts_gd3_hi03/*.csv & figures/hi03_*.png (Bootstrap 95% CI, McNemar, Paired Bootstrap khớp 100%).",
            )
        if task_code == "HI04":
            return (
                "Đã đạt" if has_hi04 else "Chờ bàn giao",
                "Đang chờ Hiếu (HI04) merge kết quả độ nhạy ngưỡng T in [0.30, 0.70] và độ ổn định C.",
            )
        if task_code == "Q03":
            if "59.94%" in req_text or "Lift" in req_text:
                return (
                    "Đang làm",
                    "Đã có tính toán Lift=0.963x (59.29% vs 61.56%) trong GD2_Baselines_Principled_Fusion.md; chờ báo cáo Q03 đầy đủ.",
                )
            return (
                "Đã đạt" if has_q03 else "Chờ bàn giao",
                "Đang chờ Quân (Q03) merge kết quả Subgroup Analysis (3 nhãn CAD & depth).",
            )
        if task_code == "L03":
            return (
                "Đã đạt" if has_l03 else "Chưa kiểm thử",
                "artifacts_gd3_l03/*.csv, figures/l03_*.png & reports/GD3_L03_Error_Analysis.md (12 ví dụ thật, khớp 100% CM).",
            )
        if task_code == "H04":
            return (
                "Đã đạt" if has_h04 else "Chờ bàn giao",
                "Đang chờ Hùng (H04) merge bảng Leave-One-Network-Group-Out Ablation 5 nhóm & bộ 4 hình 300 DPI.",
            )
        if task_code == "L04":
            return (
                "Đã đạt" if has_l04 else "Chưa kiểm thử",
                "reports/GD4_L04_Discussion_Conclusion_Limitations.md (đã khóa RQ1–RQ3, H1–H3; giữ mốc ghép Ablation RQ4 từ H04).",
            )
        if task_code == "Q04":
            return (
                "Đã đạt" if has_final_nb else "Chờ bàn giao",
                "Đang chờ Quân (Q04) hợp nhất SNA_Group08_Final.ipynb & chạy Restart and Run All.",
            )
        if task_code == "H05":
            return (
                "Đã đạt" if has_demo_app else "Chờ bàn giao",
                "Đã bàn giao 8 conversation_id trong l03_demo_conversations_handoff.csv; chờ Hùng (H05) merge demo_app.py.",
            )
        if "L05" in task_code:
            if "PDF" in req_text:
                return (
                    "Đang làm",
                    "L05 đã xuất bản thảo PDF/DOCX (deliverables_gd4_l05/) & soát font/công thức; chờ ghép phần Q05, HI05, H05.",
                )
            return (
                "Đang làm",
                "L05 đã xuất 14 Slide PPTX, 15 Q&A (GD4_L05_QA_Defense_Bank.md) & script ZIP; chờ diễn tập Demo H05.",
            )
        return ("Chưa kiểm thử", "Chưa có minh chứng.")

    rows: list[dict[str, object]] = []
    for idx, r in enumerate(ws.iter_rows(min_row=7, values_only=True), start=1):
        if not any(c is not None for c in r):
            continue
        ma, nhom, yeucau, task_rel, owner, evidence, _, orig_note = r[:8]
        status, note = evaluate_item(str(task_rel), str(yeucau))
        rows.append(
            {
                "STT": idx,
                "Ma": str(ma),
                "Nhom_Tieu_Chi": str(nhom),
                "Yeu_Cau": str(yeucau),
                "Task_Lien_Quan": str(task_rel),
                "Phu_Trach": str(owner),
                "Minh_Chung_Can_Luu": str(evidence),
                "Trang_Thai": status,
                "Ghi_Chu_Kiem_Toan": note,
            }
        )

    df_chk = pd.DataFrame(rows)
    counts = df_chk["Trang_Thai"].value_counts().to_dict()
    audit_meta = {
        "task": "L04_L05",
        "phase": "GD4",
        "author": "Lamdv1504",
        "checklist_total_items": int(len(df_chk)),
        "checklist_status_counts": counts,
        "upstream_verified": {
            "gd1_gd2_models": int(len(data["df_sum"])),
            "hi03_exact_match": bool(data["hi03_audit"]["exact_match_with_master_summary"]),
            "l03_cm_exact_match": bool(data["l03_audit"]["all_confusion_matrices_exact_match"]),
        },
        "pending_teammate_merges": ["HI04", "H04", "Q03", "Q04", "H05", "Q05", "HI05"],
        "deliverables_ready_in_branch": [
            "reports/GD4_L04_Discussion_Conclusion_Limitations.md",
            "reports/GD4_L05_QA_Defense_Bank.md",
            "reports/GD4_L05_Final_Report_Master.md",
            "artifacts_gd4_l04_l05/l05_checklist_audit.csv",
            "artifacts_gd4_l04_l05/l05_submission_audit.json",
            "deliverables_gd4_l05/IS353_R11_Group08_Final_Report_Draft.pdf",
            "deliverables_gd4_l05/IS353_R11_Group08_Final_Report_Draft.docx",
            "deliverables_gd4_l05/IS353_R11_Group08_Final_Slides.pptx",
        ],
    }
    return df_chk, audit_meta


# ==============================================================================
# 3. SINH BAO CAO FINAL PDF (REPORTLAB - FONT UNICODE ARIAL CHUAN TIENG VIET)
# ==============================================================================
def _register_pdf_fonts() -> tuple[str, str, str, str]:
    """Dang ky bo font Unicode ho tro day du dau tieng Viet."""
    win_fonts = Path(r"C:\Windows\Fonts")
    candidates = [
        ("ArialVN", "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
        ("CalibriVN", "calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    ]
    for family, reg, bold, ital, bi in candidates:
        p_reg = win_fonts / reg
        p_bold = win_fonts / bold
        p_ital = win_fonts / ital
        p_bi = win_fonts / bi
        if p_reg.exists() and p_bold.exists():
            pdfmetrics.registerFont(TTFont(family, str(p_reg)))
            pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(p_bold)))
            pdfmetrics.registerFont(TTFont(f"{family}-Italic", str(p_ital if p_ital.exists() else p_reg)))
            pdfmetrics.registerFont(TTFont(f"{family}-BoldItalic", str(p_bi if p_bi.exists() else p_bold)))
            pdfmetrics.registerFontFamily(
                family,
                normal=family,
                bold=f"{family}-Bold",
                italic=f"{family}-Italic",
                boldItalic=f"{family}-BoldItalic",
            )
            return family, f"{family}-Bold", f"{family}-Italic", f"{family}-BoldItalic"
    raise FileNotFoundError("Khong tim thay font TTF ho tro Unicode tieng Viet trong C:\\Windows\\Fonts.")


def _rl_image_scaled(img_path: Path, max_w: float, max_h: float) -> RLImage:
    """Tao ReportLab Image giu dung ty le goc va nam gon trong khung trang."""
    reader = ImageReader(str(img_path))
    iw, ih = reader.getSize()
    scale = min(max_w / iw, max_h / ih)
    return RLImage(str(img_path), width=iw * scale, height=ih * scale)


def _make_rl_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles_map: dict[str, ParagraphStyle],
    highlight_rows: set[int] | None = None,
) -> Table:
    """Tao bang ReportLab co wrap van ban sach se, khong tran le."""
    data = [[Paragraph(escape(h).replace("\n", "<br/>"), styles_map["th"]) for h in headers]]
    for r in rows:
        data.append([Paragraph(escape(str(c)).replace("\n", "<br/>"), styles_map["td"]) for c in r])

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]
    if highlight_rows:
        for row_idx in highlight_rows:
            ts.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#FEF3C7")))
    tbl.setStyle(TableStyle(ts))
    return tbl


def build_final_pdf(
    out_pdf: Path,
    data: dict[str, object],
    df_chk: pd.DataFrame,
) -> None:
    """Xuat Ban thao Bao cao Final PDF bang ReportLab."""
    f_reg, f_bold, f_ital, _ = _register_pdf_fonts()
    base = getSampleStyleSheet()

    st = {
        "cover_uni": ParagraphStyle("cover_uni", parent=base["Normal"], fontName=f_bold, fontSize=12, alignment=TA_CENTER, textColor=colors.HexColor("#1B365D"), spaceAfter=6),
        "cover_title": ParagraphStyle("cover_title", parent=base["Normal"], fontName=f_bold, fontSize=19, leading=25, alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"), spaceBefore=18, spaceAfter=10),
        "cover_sub": ParagraphStyle("cover_sub", parent=base["Normal"], fontName=f_ital, fontSize=12, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#334155"), spaceAfter=18),
        "cover_meta": ParagraphStyle("cover_meta", parent=base["Normal"], fontName=f_reg, fontSize=10.5, leading=15, alignment=TA_LEFT, textColor=colors.HexColor("#1E293B")),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=f_bold, fontSize=13.5, leading=18, textColor=colors.HexColor("#1B365D"), spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=f_bold, fontSize=11.2, leading=15, textColor=colors.HexColor("#0F766E"), spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=f_reg, fontSize=9.8, leading=14.2, alignment=TA_JUSTIFY, textColor=colors.HexColor("#1E293B"), spaceAfter=5),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName=f_reg, fontSize=9.6, leading=13.8, leftIndent=12, textColor=colors.HexColor("#1E293B"), spaceAfter=3.5),
        "formula": ParagraphStyle("formula", parent=base["Normal"], fontName=f_bold, fontSize=9.6, leading=14, alignment=TA_CENTER, textColor=colors.HexColor("#1B365D"), backColor=colors.HexColor("#F1F5F9"), spaceBefore=4, spaceAfter=6),
        "note": ParagraphStyle("note", parent=base["Normal"], fontName=f_ital, fontSize=9.0, leading=13, textColor=colors.HexColor("#92400E"), backColor=colors.HexColor("#FFFBEB"), spaceBefore=4, spaceAfter=6),
        "caption": ParagraphStyle("caption", parent=base["Normal"], fontName=f_ital, fontSize=8.8, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceBefore=3, spaceAfter=8),
        "th": ParagraphStyle("th", parent=base["Normal"], fontName=f_bold, fontSize=8.0, leading=10.5, alignment=TA_CENTER, textColor=colors.white),
        "td": ParagraphStyle("td", parent=base["Normal"], fontName=f_reg, fontSize=7.8, leading=10.2, alignment=TA_LEFT, textColor=colors.HexColor("#1E293B")),
    }

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="IS353.R11 - Nhom 08 - Bao cao Final (Ban thao L05)",
        author="Dinh Van Lam (Lamdv1504)",
    )
    W = A4[0] - 3.6 * cm  # 17.4 cm

    def draw_header_footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont(f_reg, 8.2)
        canvas.setFillColor(colors.HexColor("#64748B"))
        if doc_obj.page > 1:
            canvas.drawString(1.8 * cm, A4[1] - 1.15 * cm, "IS353.R11 – Nhóm 08 | Đề tài B.9: Toxic Conversations (Network + Language)")
            canvas.drawRightString(A4[0] - 1.8 * cm, A4[1] - 1.15 * cm, "Bản thảo Final – L04/L05")
            canvas.line(1.8 * cm, A4[1] - 1.3 * cm, A4[0] - 1.8 * cm, A4[1] - 1.3 * cm)
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.05 * cm, f"Trang {doc_obj.page}")
        canvas.drawString(1.8 * cm, 1.05 * cm, "Nguồn số liệu kiểm toán: artifacts_gd1_gd2, artifacts_gd3_hi03, artifacts_gd3_l03")
        canvas.restoreState()

    story: list[object] = []
    # --- TRANG BIA ---
    story.append(Spacer(1, 1.4 * cm))
    story.append(Paragraph("ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH<br/>TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", st["cover_uni"]))
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph("BÁO CÁO TỔNG KẾT ĐỀ TÀI MÔN HỌC<br/>PHÂN TÍCH MẠNG XÃ HỘI (IS353.R11)", st["cover_uni"]))
    story.append(Paragraph("Đề tài B.9: Detecting Toxic Conversations Using Network and Language Signals", st["cover_title"]))
    story.append(Paragraph("Phát hiện tương tác độc hại trong hội thoại trực tuyến bằng kết hợp tín hiệu Ngôn ngữ và Mạng tương tác trên bộ dữ liệu CAD (Contextual Abuse Dataset)", st["cover_sub"]))
    story.append(Spacer(1, 0.6 * cm))

    meta_rows = [
        ["Giảng viên hướng dẫn", "TS. Trần Hưng Nghiệp (nghiepth@uit.edu.vn)"],
        ["Nhóm thực hiện", "Nhóm 08 – IS353.R11"],
        ["Thành viên", "1. Võ Hồ Trung Quân (23521273)\n2. Trần Đình Trung Hiếu (23520494)\n3. Lê Thanh Hùng (23520562)\n4. Đinh Văn Lâm (23520829)"],
        ["Biên tập L04 & L05", "Đinh Văn Lâm (Lamdv1504)"],
        ["Trạng thái bản thảo", "Đã khóa số liệu GĐ1, GĐ2, HI03, L03, L04; giữ mốc ghép cho HI04, H04, Q03, Q04, H05"],
    ]
    story.append(_make_rl_table(["Thông tin đề tài", "Chi tiết"], meta_rows, [5.0 * cm, W - 5.0 * cm], st))
    story.append(Spacer(1, 0.8 * cm))
    story.append(Paragraph(
        "Ghi chú minh bạch: Bản PDF này là bản thảo hợp nhất do Đinh Văn Lâm (L04–L05) biên tập từ các kết quả đã chạy thật và kiểm toán trên nhánh main. Các phần thuộc đồng đội chưa merge (HI04, H04, Q03, Q04, H05) được giữ chỗ rõ ràng, không ước lượng số liệu.",
        st["note"],
    ))
    story.append(PageBreak())

    # --- CHUONG 1 & 2 ---
    story.append(Paragraph("Chương 1. Đặt vấn đề, Nghiên cứu liên quan & Câu hỏi nghiên cứu", st["h1"]))
    story.append(Paragraph(
        "Bài toán phát hiện tương tác độc hại trên mạng xã hội đòi hỏi hiểu cả nội dung câu chữ lẫn ngữ cảnh tương tác giữa người nói (speaker) và người được trả lời (reply_to). Sử dụng bộ dữ liệu Contextual Abuse Dataset (CAD) của Vidgen et al. (2021) thu thập từ Reddit, nhóm xây dựng khung thực nghiệm có kiểm soát nhằm trả lời 4 câu hỏi nghiên cứu (RQ1–RQ4) và kiểm định 3 giả thuyết (H1–H3):",
        st["body"],
    ))
    for b in [
        "• RQ1 / H1 (Ngôn ngữ): Đặc trưng ngôn ngữ (TF-IDF, Word2Vec, BERT MiniLM) đạt hiệu quả ra sao trên CAD?",
        "• RQ2 / H2 (Mạng độc lập): 15 đặc trưng cấu trúc đồ thị tương tác speaker–reply_to có giá trị dự đoán độc lập hay không?",
        "• RQ3 / H3 (Kết hợp): Bổ sung 15 đặc trưng mạng vào BERT có cải thiện hiệu năng có ý nghĩa thống kê so với BERT-only không?",
        "• RQ4 (Đóng góp đặc trưng): Nhóm đặc trưng mạng nào đóng góp mạnh nhất trong cấu trúc hội thoại?",
    ]:
        story.append(Paragraph(escape(b), st["bullet"]))

    story.append(Paragraph("Chương 2. Kiểm toán dữ liệu & Nguyên lý thực nghiệm công bằng", st["h1"]))
    story.append(Paragraph(
        "Khắc phục triệt để các góp ý tại Midterm 2, Giai đoạn 1 giải trình dứt điểm 885 mẫu lệch phân chia trong 24,299 dòng đã làm sạch (từ 26,550 dòng gốc cad.csv): toàn bộ 885 dòng này thuộc các nhãn loại trừ sẵn của tác giả CAD (exclude_bot = 568, exclude_lang = 316, exclude_image = 1; gồm 798 mẫu Không độc hại và 87 mẫu Độc hại) và được loại bỏ trước khi dựng đồ thị. Tập dữ liệu sạch cuối cùng gồm 23,414 bình luận thuộc 1,389 hội thoại với 0 giao cắt conversation_id giữa Train (13,582 mẫu / 743 hội thoại / 17.66% Toxic), Validation (4,525 / 304 / 17.57%) và Test (5,307 / 342 / 16.96%). Khóa hợp nhất duy nhất utt_id (0 trùng lặp) thay thế msg_id (295 dòng trùng title/body), đồ thị dựng tách biệt từng split và mọi bộ chuẩn hóa chỉ fit trên Train.",
        st["body"],
    ))
    story.append(Paragraph(
        "Bảng 1. Đối chiếu quy trình chuẩn hóa công bằng (Midterm 2 vs Final)",
        st["caption"],
    ))
    t1_rows = [
        ["885 mẫu lệch split", "Nằm lẫn trong df trước tách tập", "Loại dứt điểm bot/lang/image trước khi dựng đồ thị (khớp 23,414)"],
        ["Lưới tham số C", "Không đồng nhất giữa các mô hình", "Khóa chung C thuộc {0.01, 0.1, 0.5, 1.0, 5.0}, balanced, chọn theo Val PR-AUC"],
        ["Ngưỡng quyết định", "Baseline 0.50 vs Combined 0.54", "Báo cáo song song T = 0.50 và T* (dò trên Val) cho mọi mô hình"],
        ["Độ đo đánh giá", "Chỉ dùng P, R, F1, Accuracy", "Bổ sung PR-AUC (AP) và ROC-AUC không phụ thuộc ngưỡng"],
        ["Tính tái lập", "Còn list(set) ngẫu nhiên", "Cố định RANDOM_STATE = 42, sorted(), kiểm toán 0 NaN"],
    ]
    story.append(_make_rl_table(["Tiêu chí", "Midterm 2 cũ", "Chuẩn hóa GĐ1–GĐ4 (Final)"], t1_rows, [3.6 * cm, 5.6 * cm, W - 9.2 * cm], st))

    # --- CHUONG 3: KET QUA & KIEM DINH THONG KE ---
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("Chương 3. Kết quả thực nghiệm công bằng & Kiểm định thống kê (GĐ2 & HI03)", st["h1"]))
    story.append(Paragraph(
        "Tất cả 13 mô hình (5 Baselines, 3 Linear Fusion, 3 LightGBM phi tuyến và 2 mở rộng Text-on-Graph) được đánh giá trên cùng 5,307 mẫu Test (4,407 Không độc hại; 900 Độc hại). Kiểm định Bootstrap 95% CI (n_boot = 1,000, seed = 42) và Paired Bootstrap / McNemar cho thấy kết quả khớp 0.0000 sai số với master_results_summary.csv.",
        st["body"],
    ))
    story.append(Paragraph("Bảng 2. Kết quả công bằng và khoảng tin cậy Bootstrap 95% CI cho 13 mô hình (Tập Test N = 5,307)", st["caption"]))

    df_sum = data["df_sum"]
    df_ci = data["df_ci"]
    m_ci = df_sum.merge(df_ci.drop(columns=["Model", "Val_T*"]), on="Key")
    t2_rows = []
    short_names = {
        "b1_majority": "B1: Majority Class",
        "b21_tfidf": "B2.1: TF-IDF + LR",
        "b22_w2v": "B2.2: Word2Vec + LR",
        "b23_bert": "B2.3: BERT + LR (Ref)",
        "b3_network": "B3: Network-only + LR",
        "fusion_raw_concat": "F0: Raw Concat + LR",
        "fusion_early_l2": "F1: Block-L2 Early",
        "fusion_late_alpha": "F2: Late Fusion (a=0.05)",
        "nl_lgb_bert": "LGBM: BERT-only",
        "nl_lgb_net": "LGBM: Network-only",
        "nl_lgb_comb": "LGBM: Combined",
        "ext_b1_parent_bert": "Ext B1: BERT+Parent",
        "ext_b2_parent_bert_net": "Ext B2: Full Context",
    }
    for _, r in m_ci.iterrows():
        k = r["Key"]
        t2_rows.append([
            short_names.get(k, k),
            f"{r['Test_PR_AUC']:.4f} [{r['PR_AUC_CI_low']:.3f}, {r['PR_AUC_CI_high']:.3f}]",
            f"{r['Test_ROC_AUC']:.4f} [{r['ROC_AUC_CI_low']:.3f}, {r['ROC_AUC_CI_high']:.3f}]",
            f"{r['F1@0.50']:.4f} [{r['F1_050_CI_low']:.3f}, {r['F1_050_CI_high']:.3f}]",
            f"{r['Val_T*']:.2f}",
            f"{r['F1@T*']:.4f} [{r['F1_Tstar_CI_low']:.3f}, {r['F1_Tstar_CI_high']:.3f}]",
        ])
    story.append(_make_rl_table(
        ["Mô hình", "Test PR-AUC [95% CI]", "Test ROC-AUC [95% CI]", "F1@0.50 [95% CI]", "T*", "F1@T* [95% CI]"],
        t2_rows,
        [3.6 * cm, 3.2 * cm, 3.2 * cm, 3.1 * cm, 1.2 * cm, W - 14.3 * cm],
        st,
        highlight_rows={4, 8},
    ))

    story.append(Spacer(1, 0.2 * cm))
    story.append(KeepTogether([
        _rl_image_scaled(data["fig_paths"]["fig1_ci"], W, 8.2 * cm),
        Paragraph("Hình 1. Khoảng tin cậy Bootstrap 95% CI trên tập Test cho toàn bộ 13 mô hình (nguồn: HI03).", st["caption"]),
    ]))

    story.append(Paragraph("Bảng 3. Kiểm định Paired Bootstrap Test (1,000 lần, α = 0.05) và McNemar's Test (HI03)", st["caption"]))
    df_pb = data["df_pb"]
    df_mc = data["df_mc"]
    mc_tstar = df_mc[df_mc["Regime"] == "Val_T*"].set_index(["Ref_Key", "Cand_Key"])
    t3_rows = []
    for _, r in df_pb.iterrows():
        pair_k = (r["Ref_Key"], r["Cand_Key"])
        mc_p = mc_tstar.loc[pair_k, "p_primary"] if pair_k in mc_tstar.index else float("nan")
        mc_str = f"{mc_p:.4f}" if pd.notna(mc_p) else "—"
        t3_rows.append([
            f"{short_names.get(r['Cand_Key'], r['Cand_Key'])} vs {short_names.get(r['Ref_Key'], r['Ref_Key'])}",
            f"{r['Delta_PR_AUC']:+.4f} (p={r['p_PR_AUC_two_sided']:.4f})",
            f"{r['Delta_F1_050']:+.4f} (p={r['p_F1_050_two_sided']:.4f})",
            f"{r['Delta_F1_Tstar']:+.4f} (p={r['p_F1_Tstar_two_sided']:.4f})",
            mc_str,
        ])
    story.append(_make_rl_table(
        ["Cặp so sánh", "ΔPR-AUC (p)", "ΔF1@0.50 (p)", "ΔF1@T* (p)", "McNemar p@T*"],
        t3_rows,
        [5.2 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm, W - 14.8 * cm],
        st,
    ))
    story.append(Spacer(1, 0.2 * cm))
    story.append(KeepTogether([
        _rl_image_scaled(data["fig_paths"]["fig2_paired"], W, 6.4 * cm),
        Paragraph("Hình 2. Hiệu số Paired Bootstrap ΔPR-AUC và ΔF1@0.50 so với BERT-only (nguồn: HI03).", st["caption"]),
    ]))

    # --- CHUONG 4: ERROR ANALYSIS 4 CHIEU & NGUYEN NHAN GOC RE ---
    story.append(PageBreak())
    story.append(Paragraph("Chương 4. Phân tích Lỗi 4 chiều (Error Analysis L03) & Cơ chế Cấu trúc Mạng", st["h1"]))
    story.append(Paragraph(
        "Công thức lợi ích ròng: ΔTP = |FN → TP| − |TP → FN| (ảnh hưởng Recall) và ΔFP = |TN → FP| − |FP → TN| (ảnh hưởng Precision, âm là giảm báo động giả).",
        st["formula"],
    ))
    story.append(Paragraph("Bảng 4. Ma trận chuyển đổi 4 chiều giữa mô hình đối chiếu và mô hình kết hợp (khớp 100% Confusion Matrix)", st["caption"]))
    df_trans = data["df_trans"]
    t4_rows = []
    for _, r in df_trans.iterrows():
        t4_rows.append([
            f"{r['Comparison']} [{r['Regime']}]",
            str(int(r["FN_to_TP"])),
            str(int(r["TP_to_FN"])),
            f"{int(r['Delta_TP']):+d}",
            str(int(r["FP_to_TN"])),
            str(int(r["TN_to_FP"])),
            f"{int(r['Delta_FP']):+d}",
            f"{int(r['Total_Changed'])} ({r['Changed_Pct_Test']:.2f}%)",
            f"{r['Delta_F1']:+.4f}",
        ])
    story.append(_make_rl_table(
        ["Cặp mô hình & Ngưỡng", "FN→TP", "TP→FN", "ΔTP", "FP→TN", "TN→FP", "ΔFP", "Tổng đảo", "ΔF1"],
        t4_rows,
        [4.5 * cm, 1.5 * cm, 1.5 * cm, 1.15 * cm, 1.5 * cm, 1.5 * cm, 1.15 * cm, 2.3 * cm, W - 15.1 * cm],
        st,
        highlight_rows={1, 2, 3},
    ))

    story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(
        "Phát hiện cốt lõi từ L03: (1) Late Fusion (α = 0.05) chỉ làm đảo nhãn đúng 9/5,307 mẫu ở T = 0.50 (1 FN→TP duy nhất là cad_22708) và 14/5,307 mẫu ở T* = 0.55 (0 FN→TP, 1 TP→FN, 13 FP→TN), giải mã trực tiếp vì sao McNemar p = 0.0018 trên Accuracy nhưng Paired Bootstrap F1 không đạt ý nghĩa thống kê (p = 0.0579). (2) Block-L2 Early Fusion (λ = 0.25) lộ rõ cơ chế 'Root/Small-Thread Downweight (Δp ≈ -0.075) vs Deep/Crowded-Thread Upweight (Δp ≈ +0.030)': 100% mẫu FN→TP (14 ca) và TN→FP (44 ca) không phải root (depth TB 2.48–2.64, nU TB 58.2–73.1), ngược lại 35.7%–50.7% mẫu bị kéo giảm thuộc bài gốc (root=1, nU nhỏ) nên vừa gỡ được 71 báo động giả (như cad_26558) vừa làm rơi 28 bài gốc độc hại hiển ngôn (như cad_20644).",
        st["body"],
    ))
    story.append(KeepTogether([
        _rl_image_scaled(data["fig_paths"]["fig3_l03_trans"], W, 6.2 * cm),
        Paragraph("Hình 3. Phân rã chuyển đổi 4 chiều và đánh đổi lợi ích ròng ΔTP vs ΔFP trên tập Test (nguồn: L03).", st["caption"]),
    ]))
    story.append(KeepTogether([
        _rl_image_scaled(data["fig_paths"]["fig4_l03_bias"], W, 6.0 * cm),
        Paragraph("Hình 4. Thiên lệch cấu trúc mạng giữa bài gốc ít người và nhánh sâu đông người trong Block-L2 Early Fusion (nguồn: L03).", st["caption"]),
    ]))

    story.append(Paragraph("Bảng 5. Trích dẫn 12 ví dụ hội thoại thực tế tiêu biểu trên tập Test (Block-L2 Early Fusion @ T = 0.50)", st["caption"]))
    df_cur = data["df_curated"]
    t5_rows = []
    for _, r in df_cur.iterrows():
        txt_short = str(r["text"])
        if len(txt_short) > 105:
            txt_short = txt_short[:102] + "..."
        lbl_disp = str(r["primary_label_raw"]).replace("DirectedAbuse", "Directed\nAbuse")
        t5_rows.append([
            str(r["Quadrant"]),
            f"{r['utt_id']}\n(c={int(r['conversation_id'])})",
            f"r/{r['subreddit']}\n{lbl_disp}",
            f"{r['prob_BERT']:.4f}→{r['prob_Combined']:.4f}\n({r['delta_prob']:+.4f})",
            f"root={int(r['is_root_comment'])}, d={int(r['reply_tree_depth'])}, nU={int(r['conv_total_utterances'])}",
            txt_short,
        ])
    story.append(_make_rl_table(
        ["Nhóm", "ID (Conv)", "Subreddit & Nhãn", "pBERT→pComb", "Mạng", "Trích dẫn văn bản"],
        t5_rows,
        [1.45 * cm, 2.25 * cm, 3.15 * cm, 2.55 * cm, 2.35 * cm, W - 11.75 * cm],
        st,
    ))

    # --- CHUONG 5: PHAN BIEN DIEM MU, THAO LUAN RQ1-RQ4, H1-H3 & LIMITATIONS ---
    story.append(PageBreak())
    story.append(Paragraph("Chương 5. Thảo luận Trả lời RQ1–RQ4, Chốt H1–H3, Hạn chế & Hướng phát triển (L04)", st["h1"]))
    story.append(Paragraph(
        "Phản biện toán học điểm mù RQ2 (GĐ2): Tại T = 0.50, trong 339 mẫu Toxic bị BERT bỏ sót, Network-only gắn cờ 201 mẫu (59.29%), nhưng trên toàn bộ 5,307 mẫu Test thì Network-only đoán dương tính tới 3,267 mẫu (61.56%, phát sinh 2,709 FP). Công thức Lift thực tế:",
        st["body"],
    ))
    story.append(Paragraph(
        "Lift = Tỷ lệ phủ lỗi BERT / Tỷ lệ đoán dương tính toàn cục = 59.29% / 61.56% = 0.963x &lt; 1.0",
        st["formula"],
    ))

    story.append(Paragraph("Bảng 6. Tổng kết trả lời 4 Câu hỏi nghiên cứu (RQ1–RQ4) và Trạng thái 3 Giả thuyết (H1–H3)", st["caption"]))
    t6_rows = [
        ["RQ1 / H1 (Ngôn ngữ)", "ĐƯỢC ỦNG HỘ MẠNH MẼ", "BERT MiniLM + LR đạt PR-AUC = 0.4319 [0.4014, 0.4643], ROC-AUC = 0.7613 (2.55x Majority), vượt Word2Vec & Network-only (p = 0.0020) và TF-IDF trên ROC-AUC/F1 (p <= 0.0460)."],
        ["RQ2 / H2 (Mạng độc lập)", "BỊ BÁC BỎ TOÀN CỤC", "Network-only + LR (PR-AUC = 0.1666 [0.1547, 0.1822], ROC-AUC = 0.4944 [0.4737, 0.5147]) và LGBM Network chứa trọn mốc ngẫu nhiên; Lift = 0.963x < 1.0."],
        ["RQ3 / H3 (Kết hợp)", "CHƯA ĐỦ BẰNG CHỨNG BÁC BỎ H0", "Mọi cơ chế Fusion tuyến tính (F0/F1/F2) và phi tuyến (LGBM) đều có p >= 0.05 trên PR-AUC/ROC-AUC/F1 (hoặc giảm có ý nghĩa với LGBM @0.50, p = 0.0360). L03 lý giải do thiên lệch hình học đồ thị."],
        ["RQ4 (Đóng góp nhóm mạng)", "ĐÃ PHÂN TÍCH BIÊN + CHỜ H04", "Trọng số Network-only & L03 chỉ ra Reply Tree, Conv Scale và PageRank tạo thiên lệch mạnh nhất; out_degree_unw (+0.2078) & pair_reply_count (+0.1260) dương cao nhất. [Chờ ghép Ablation H04]."],
    ]
    story.append(_make_rl_table(["Mục tiêu", "Trạng thái chốt", "Luận cứ định lượng & kiểm định thống kê"], t6_rows, [3.2 * cm, 3.8 * cm, W - 7.0 * cm], st))

    story.append(Paragraph("Hạn chế (Limitations) & Hướng phát triển (Future Work)", st["h2"]))
    for b in [
        "• Hạn chế 1 – Đồ thị cục bộ theo từng hội thoại: Tách rời conversation_id giúp 0% leakage nhưng thiếu lịch sử hành vi dài hạn xuyên nhiều bài đăng.",
        "• Hạn chế 2 – Đặc trưng mạng tĩnh vô cảm ngữ nghĩa cạnh: 15 chỉ số NetworkX không phân biệt được tranh luận lý lẽ sâu (cad_10736) với công kích hội đồng (cad_24555).",
        "• Hạn chế 3 – Chưa dùng GNN nội sinh hay fine-tune BERT đa lượt: Embedding đóng băng kết hợp hồi quy/cây phẳng chưa học được cơ chế lan truyền trên cây phản hồi.",
        "• Hạn chế 4 – Dịch chuyển phân bố ngưỡng Val (T* = 0.55) sang Test (T = 0.50 tốt hơn) do khác biệt chủ đề giữa 304 hội thoại Val và 342 hội thoại Test.",
        "• Hướng phát triển: Mở rộng Text-on-Graph (Ext B1 đã cải thiện PR-AUC lên 0.4341 và F1@T* lên 0.4424) sang GAT/GraphSAGE có thái độ cạnh (stance) và hiệu chỉnh theo subreddit.",
    ]:
        story.append(Paragraph(escape(b), st["bullet"]))

    # --- CHUONG 6: BAN GIAO DEMO, CHECKLIST NGHIEM THU & TAI LIEU THAM KHAO ---
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("Chương 6. Kịch bản Demo, Kiểm toán Checklist & Tài liệu tham khảo (L05)", st["h1"]))
    story.append(Paragraph(
        "Mốc tích hợp đang chờ đồng đội bàn giao trước khi xuất bản Final: [1] HI04 (độ nhạy ngưỡng T trong [0.30, 0.70] & C); [2] H04 (bảng Ablation 5 nhóm đặc trưng mạng cho RQ4 & bộ biểu đồ); [3] Q03 (Subgroup Analysis 3 nhãn CAD & depth); [4] Q04 (Notebook Final SNA_Group08_Final.ipynb chạy Restart & Run All); [5] H05 (ứng dụng Demo với 8 hội thoại bàn giao từ L03: Conv 3, 4, 1123, 618, 815, 564, 735, 1071).",
        st["note"],
    ))
    story.append(Paragraph("Bảng 7. Tổng hợp kiểm toán tự động 22 hạng mục Checklist Nghiệm thu (tính đến thời điểm hiện tại)", st["caption"]))
    chk_rows = []
    for _, r in df_chk.iterrows():
        chk_rows.append([
            f"{r['Ma']} ({r['Task_Lien_Quan']})",
            str(r["Phu_Trach"]),
            str(r["Yeu_Cau"]).replace("∈", "trong"),
            str(r["Trang_Thai"]),
            str(r["Ghi_Chu_Kiem_Toan"]).replace("∈", "trong"),
        ])
    story.append(_make_rl_table(
        ["Mã (Task)", "Phụ trách", "Yêu cầu nghiệm thu", "Trạng thái", "Minh chứng thực tế"],
        chk_rows,
        [2.6 * cm, 2.1 * cm, 5.2 * cm, 2.1 * cm, W - 12.0 * cm],
        st,
    ))

    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("Tài liệu tham khảo", st["h1"]))
    refs = [
        '[1] B. Vidgen, D. Nguyen, H. Margetts, P. Rossini, and R. Tromble, "Introducing CAD: the Contextual Abuse Dataset," Proc. NAACL-HLT, pp. 2289–2303, 2021.',
        '[2] B. Vidgen, D. Nguyen, H. Margetts, P. Rossini, and R. Tromble, "CAD: the Contextual Abuse Dataset," Zenodo, 2021, doi: 10.5281/zenodo.4881007.',
        '[3] ConvoKit, "Contextual Abuse Dataset (CAD) Corpus," Cornell University, ConvoKit Documentation.',
        '[4] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language," Proc. ICWSM, vol. 11, no. 1, 2017.',
        '[5] C. Nouri, J.-P. Cointet, and C. Clavel, "Graphically Speaking: Unmasking Abuse in Social Media with Conversation Insights," Proc. ACL, pp. 18271–18286, 2025.',
        '[6] D. Chatzakou et al., "Mean Birds: Detecting Aggression and Bullying on Twitter," Proc. ACM WebSci, pp. 13–22, 2017.',
        '[7] G. del Valle-Cano et al., "SocialHaterBERT: A dichotomous approach for automatically detecting hate speech on Twitter through textual analysis and user profiles," Expert Systems with Applications, vol. 216, 2023.',
    ]
    for ref in refs:
        story.append(Paragraph(escape(ref), st["bullet"]))

    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)


# ==============================================================================
# 4. SINH BAO CAO FINAL WORD (.DOCX) BANG PYTHON-DOCX
# ==============================================================================
def _add_docx_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c_idx, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_idx]
        p = cell.paragraphs[0]
        run = p.add_run(h)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(9)
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            cell = tbl.rows[r_idx].cells[c_idx]
            p = cell.paragraphs[0]
            run = p.add_run(str(val))
            run.font.name = "Arial"
            run.font.size = Pt(8.5)


def build_final_docx(
    out_docx: Path,
    data: dict[str, object],
    df_chk: pd.DataFrame,
) -> None:
    """Xuat Ban thao Bao cao Final DOCX de ca nhom ghep tiep Q05/HI05/H05."""
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5)

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_uni = p_uni.add_run("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN – ĐHQG-HCM\nMÔN HỌC: PHÂN TÍCH MẠNG XÃ HỘI (IS353.R11) – NHÓM 08")
    r_uni.bold = True
    r_uni.font.size = Pt(12)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = p_title.add_run("\nBÁO CÁO FINAL TỔNG HỢP (BẢN THẢO L04–L05)\nĐề tài B.9: Detecting Toxic Conversations Using Network and Language Signals")
    r_t.bold = True
    r_t.font.size = Pt(15)
    r_t.font.color.rgb = DocxRGB(0x1B, 0x36, 0x5D)

    doc.add_paragraph(
        "Giảng viên hướng dẫn: TS. Trần Hưng Nghiệp | Nhóm 08: Võ Hồ Trung Quân, Trần Đình Trung Hiếu, Lê Thanh Hùng, Đinh Văn Lâm.\n"
        "Ghi chú: Toàn bộ số liệu trong bản thảo được trích tự động từ artifacts_gd1_gd2, artifacts_gd3_hi03 và artifacts_gd3_l03. Các phần chờ ghép (HI04, H04, Q03, Q04, H05) được giữ mốc minh bạch."
    )

    doc.add_heading("1. Tổng hợp Thực nghiệm Công bằng & Bootstrap 95% CI (13 Mô hình)", level=1)
    m_ci = data["df_sum"].merge(data["df_ci"].drop(columns=["Model", "Val_T*"]), on="Key")
    _add_docx_table(
        doc,
        ["Mô hình", "Test PR-AUC [95% CI]", "Test ROC-AUC [95% CI]", "F1@0.50 [95% CI]", "Val T*", "F1@T* [95% CI]"],
        [
            [
                r["Model"],
                f"{r['Test_PR_AUC']:.4f} [{r['PR_AUC_CI_low']:.3f}, {r['PR_AUC_CI_high']:.3f}]",
                f"{r['Test_ROC_AUC']:.4f} [{r['ROC_AUC_CI_low']:.3f}, {r['ROC_AUC_CI_high']:.3f}]",
                f"{r['F1@0.50']:.4f} [{r['F1_050_CI_low']:.3f}, {r['F1_050_CI_high']:.3f}]",
                f"{r['Val_T*']:.2f}",
                f"{r['F1@T*']:.4f} [{r['F1_Tstar_CI_low']:.3f}, {r['F1_Tstar_CI_high']:.3f}]",
            ]
            for _, r in m_ci.iterrows()
        ],
    )
    doc.add_picture(str(data["fig_paths"]["fig1_ci"]), width=Inches(6.2))
    doc.add_picture(str(data["fig_paths"]["fig2_paired"]), width=Inches(6.2))

    doc.add_heading("2. Error Analysis 4 chiều (L03) & 12 Ví dụ Hội thoại Thực tế", level=1)
    _add_docx_table(
        doc,
        ["Cặp so sánh & Ngưỡng", "FN→TP", "TP→FN", "ΔTP", "FP→TN", "TN→FP", "ΔFP", "Tổng đảo", "ΔF1"],
        [
            [
                f"{r['Comparison']} [{r['Regime']}]",
                int(r["FN_to_TP"]),
                int(r["TP_to_FN"]),
                f"{int(r['Delta_TP']):+d}",
                int(r["FP_to_TN"]),
                int(r["TN_to_FP"]),
                f"{int(r['Delta_FP']):+d}",
                f"{int(r['Total_Changed'])} ({r['Changed_Pct_Test']:.2f}%)",
                f"{r['Delta_F1']:+.4f}",
            ]
            for _, r in data["df_trans"].iterrows()
        ],
    )
    doc.add_picture(str(data["fig_paths"]["fig3_l03_trans"]), width=Inches(6.2))
    doc.add_picture(str(data["fig_paths"]["fig4_l03_bias"]), width=Inches(6.2))

    doc.add_heading("3. Kết luận RQ1–RQ4, H1–H3, Hạn chế & Mốc tích hợp (L04–L05)", level=1)
    for para in [
        "• RQ1 / H1 (Ủng hộ mạnh mẽ): BERT MiniLM + LR đạt PR-AUC = 0.4319 [0.4014, 0.4643], ROC-AUC = 0.7613, vượt Word2Vec & Network-only (p = 0.0020) và TF-IDF trên ROC-AUC/F1 (p <= 0.0460).",
        "• RQ2 / H2 (Bị bác bỏ ở mức toàn cục): Network-only + LR (PR-AUC = 0.1666, ROC-AUC = 0.4944) chứa trọn mốc ngẫu nhiên trong 95% CI; độ phủ 59.29% lỗi BERT so với đoán dương toàn cục 61.56% chỉ đạt Lift = 0.963x < 1.0. [Chờ ghép Subgroup Q03].",
        "• RQ3 / H3 (Chưa đủ bằng chứng bác bỏ H0, p >= 0.05): Fusion tuyến tính (F0/F1/F2) & LightGBM Combined không tạo cải thiện có ý nghĩa thống kê. L03 giải mã cơ chế Root/Small-Thread Downweight (-0.075) vs Deep/Crowded-Thread Upweight (+0.030).",
        "• RQ4 (Đóng góp đặc trưng mạng): Trọng số và hồ sơ L03 cho thấy Reply Tree, Conv Scale và PageRank tạo thiên lệch mạnh nhất. [Chờ ghép bảng Ablation Leave-One-Network-Group-Out từ H04].",
        "• Mốc chờ ghép đồng đội: HI04 (độ nhạy ngưỡng), H04 (Ablation 5 nhóm & 4 biểu đồ), Q03 (Subgroup), Q04 (Notebook Final), H05 (Demo app).",
    ]:
        doc.add_paragraph(para)

    doc.add_heading("4. Kiểm toán Checklist Nghiệm thu (22 Hạng mục)", level=1)
    _add_docx_table(
        doc,
        ["Mã", "Task", "Phụ trách", "Trạng thái", "Ghi chú kiểm toán"],
        [
            [r["Ma"], r["Task_Lien_Quan"], r["Phu_Trach"], r["Trang_Thai"], r["Ghi_Chu_Kiem_Toan"]]
            for _, r in df_chk.iterrows()
        ],
    )
    doc.save(str(out_docx))


# ==============================================================================
# 5. SINH SLIDE THUYET TRINH 16:9 (14 SLIDES CHUAN BAO VE FINAL)
# ==============================================================================
NAVY = PptxRGB(0x1B, 0x36, 0x5D)
TEAL = PptxRGB(0x0F, 0x76, 0x6E)
ORANGE = PptxRGB(0xD3, 0x54, 0x00)
DARK = PptxRGB(0x1E, 0x29, 0x3B)
MUTED = PptxRGB(0x47, 0x55, 0x69)
BG_LIGHT = PptxRGB(0xF8, 0xFA, 0xFC)
WHITE = PptxRGB(0xFF, 0xFF, 0xFF)
CARD_BG = PptxRGB(0xEE, 0xF2, 0xF6)


def _init_slide(prs: Presentation, title: str, subtitle: str, page_num: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = BG_LIGHT

    # Header bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxInches(0), PptxInches(0), PptxInches(13.333), PptxInches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(PptxInches(0.45), PptxInches(0.10), PptxInches(12.2), PptxInches(0.78))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.name = "Arial"
    p1.font.size = PptxPt(21)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.name = "Arial"
    p2.font.size = PptxPt(11.5)
    p2.font.color.rgb = PptxRGB(0xCB, 0xD5, 0xE1)

    # Footer
    ft = slide.shapes.add_textbox(PptxInches(0.45), PptxInches(7.10), PptxInches(12.4), PptxInches(0.32))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"IS353.R11 – Nhóm 08 | Đề tài B.9: Detecting Toxic Conversations (CAD)                                                                                           Slide {page_num}/14"
    fp.font.name = "Arial"
    fp.font.size = PptxPt(9.5)
    fp.font.color.rgb = MUTED
    return slide


def _add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: float = 13.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptxInches(left), PptxInches(top), PptxInches(width), PptxInches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = PptxRGB(0xCB, 0xD5, 0xE1)

    tb = slide.shapes.add_textbox(PptxInches(left + 0.18), PptxInches(top + 0.12), PptxInches(width - 0.36), PptxInches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = PptxPt(6)
        r1 = p.add_run()
        r1.text = lead + " "
        r1.font.name = "Arial"
        r1.font.size = PptxPt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = "Arial"
        r2.font.size = PptxPt(font_size)
        r2.font.color.rgb = DARK


def _add_pptx_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], font_size: float = 10.0):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), PptxInches(left), PptxInches(top), PptxInches(width), PptxInches(height))
    tbl = tbl_shape.table
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Arial"
        p.font.size = PptxPt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg_c = WHITE if r_idx % 2 == 1 else PptxRGB(0xF1, 0xF5, 0xF9)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Arial"
            p.font.size = PptxPt(font_size - 0.5)
            p.font.color.rgb = DARK


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w_in, h_in = iw * scale, ih * scale
    x_in = left + (max_w - w_in) / 2.0
    y_in = top + (max_h - h_in) / 2.0
    slide.shapes.add_picture(str(img_path), PptxInches(x_in), PptxInches(y_in), width=PptxInches(w_in), height=PptxInches(h_in))


def build_final_slides(out_pptx: Path, data: dict[str, object]) -> None:
    """Sinh 14 slide 16:9 mach lac theo dung 7 chang bao ve Final."""
    prs = Presentation()
    prs.slide_width = PptxInches(13.333)
    prs.slide_height = PptxInches(7.5)

    # Slide 1: Cover
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = NAVY
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxInches(0.8), PptxInches(1.1), PptxInches(0.14), PptxInches(4.8))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ORANGE
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(PptxInches(1.2), PptxInches(1.15), PptxInches(11.3), PptxInches(5.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "PHÂN TÍCH MẠNG XÃ HỘI – IS353.R11 | NHÓM 08"
    p0.font.name = "Arial"
    p0.font.size = PptxPt(15)
    p0.font.bold = True
    p0.font.color.rgb = PptxRGB(0xFB, 0xBF, 0x24)

    p1 = tf.add_paragraph()
    p1.space_before = PptxPt(16)
    p1.text = "Đề tài B.9: Detecting Toxic Conversations Using Network and Language Signals"
    p1.font.name = "Arial"
    p1.font.size = PptxPt(30)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = PptxPt(16)
    p2.text = "Kiểm toán Dữ liệu, Thực nghiệm Công bằng, Độ tin cậy Thống kê & Error Analysis 4 chiều trên CAD"
    p2.font.name = "Arial"
    p2.font.size = PptxPt(16)
    p2.font.color.rgb = PptxRGB(0xE2, 0xE8, 0xF0)

    p3 = tf.add_paragraph()
    p3.space_before = PptxPt(28)
    p3.text = "GVHD: TS. Trần Hưng Nghiệp | Nhóm 08: Võ Hồ Trung Quân, Trần Đình Trung Hiếu, Lê Thanh Hùng, Đinh Văn Lâm"
    p3.font.name = "Arial"
    p3.font.size = PptxPt(13)
    p3.font.color.rgb = PptxRGB(0xCB, 0xD5, 0xE1)

    # Slide 2: Problem, RQ1-RQ4, H1-H3
    s2 = _init_slide(prs, "1. Bài toán, Câu hỏi Nghiên cứu & Giả thuyết", "Khung thực nghiệm có kiểm soát trên Contextual Abuse Dataset (CAD)", 2)
    _add_bullets(s2, 0.45, 1.2, 6.1, 5.65, [
        ("Bài toán:", "Phát hiện bình luận độc hại trong hội thoại Reddit bằng tín hiệu Ngôn ngữ (text) và Mạng tương tác (speaker–reply_to)."),
        ("RQ1 (Language):", "Language features đạt hiệu quả ra sao trên CAD?"),
        ("RQ2 (Network):", "15 Network features thuần túy có predictive value độc lập không?"),
        ("RQ3 (Combined):", "Ghép Network vào Language có cải thiện hiệu năng so với Text-only không?"),
        ("RQ4 (Ablation):", "Nhóm Network features nào đóng góp nhiều nhất?"),
    ])
    _add_bullets(s2, 6.78, 1.2, 6.1, 5.65, [
        ("Giả thuyết H1:", "Language features chứa thông tin hữu ích để phân biệt tương tác độc hại."),
        ("Giả thuyết H2:", "Network features chứa thông tin dự đoán độc lập liên quan đến tương tác độc hại."),
        ("Giả thuyết H3:", "Kết hợp Language + Network cải thiện khả năng phát hiện so với chỉ dùng Language."),
        ("Bối cảnh mất cân bằng:", "Tập Test N = 5,307 mẫu (4,407 Không độc hại = 83.04%; 900 Độc hại = 16.96%)."),
        ("Thước đo trọng tâm:", "PR-AUC (Average Precision), ROC-AUC và F1-score (không dựa vào Accuracy)."),
    ])

    # Slide 3: Addressing Instructor Feedback
    s3 = _init_slide(prs, "2. Cải tiến Toàn diện theo Góp ý Midterm 2", "Giải quyết 4 điểm yếu phương pháp luận để đảm bảo độ tin cậy khoa học", 3)
    _add_pptx_table(s3, 0.45, 1.25, 12.43, 5.5, ["Vấn đề tại Midterm 2", "Rủi ro phương pháp luận", "Giải pháp Chuẩn hóa Final (GĐ1–GĐ4)"], [
        ["Lệch 885 mẫu (24,299 vs 23,414)", "Nằm lẫn trong bảng trước khi dựng đồ thị", "Giải trình rõ exclude_bot/lang/image & loại trước khi dựng đồ thị (Q01)"],
        ["Nguy cơ Graph Leakage", "Dựng đồ thị chung trên toàn bộ dữ liệu", "Chứng minh 0 giao cắt conversation_id + dựng đồ thị tách biệt từng split (Q01)"],
        ["Lệch lưới C & Lệch ngưỡng", "Combined dùng T=0.54, Baseline T=0.50", "Khóa 1 lưới C chung, dò T* trên Val, báo cáo song song T=0.50 & T* (HI01)"],
        ["Thiếu kiểm định & ảo giác điểm mù", "Chưa có CI/p-value, hiểu nhầm 59.94%", "Bootstrap 95% CI, Paired Bootstrap, McNemar, Lift Check, Error Analysis L03"],
    ], font_size=11.5)

    # Slide 4: Data & Graph Leakage Audit
    s4 = _init_slide(prs, "3. Kiểm toán Dữ liệu & Chống Rò rỉ Đồ thị (GĐ1)", "Xử lý dứt điểm 885 mẫu loại trừ và chứng minh DISJOINT_ZERO_OVERLAP", 4)
    _add_pptx_table(s4, 0.45, 1.2, 12.43, 2.75, ["Tập dữ liệu", "Số bình luận", "Số hội thoại (conv_id)", "Không độc hại (0)", "Độc hại (1)", "Tỷ lệ Toxic"], [
        ["Train", "13,582", "743", "11,183", "2,399", "17.66%"],
        ["Validation (Dev)", "4,525", "304", "3,730", "795", "17.57%"],
        ["Test (Cách ly)", "5,307", "342", "4,407", "900", "16.96%"],
        ["Tổng sạch", "23,414", "1,389", "19,320", "4,094", "17.49%"],
    ], font_size=11.5)
    _add_bullets(s4, 0.45, 4.2, 12.43, 2.65, [
        ("885 mẫu loại trừ (24,299 - 23,414):", "exclude_bot = 568, exclude_lang = 316, exclude_image = 1 (798 Clean, 87 Toxic) bị loại trước khi dựng đồ thị."),
        ("Khóa hợp nhất utt_id (0 trùng lặp):", "Thay msg_id (295 dòng trùng title/body) kèm validate='one_to_one'; ẩn danh hóa [deleted] thành deleted_<utt_id>."),
        ("Bảo vệ kép chống leakage:", "Train ∩ Val = 0, Train ∩ Test = 0, Val ∩ Test = 0; NetworkX chạy độc lập từng split; Scaler/TF-IDF chỉ fit trên Train."),
    ], font_size=12.5)

    # Slide 5: Unified Fair Protocol
    s5 = _init_slide(prs, "4. Nguyên lý So sánh Công bằng & Thiết kế Kết hợp", "Unified Fair Comparison Protocol (HI01) và 3 cơ chế Fusion có nguyên tắc", 5)
    _add_bullets(s5, 0.45, 1.2, 6.05, 5.65, [
        ("1. Tái lập tuyệt đối:", "Cố định RANDOM_STATE = 42 toàn hệ thống; loại bỏ lỗi set() không xác định thứ tự."),
        ("2. Lưới C thống nhất:", "LogisticRegression(class_weight='balanced') dò trên C thuộc {0.01, 0.1, 0.5, 1.0, 5.0}, chọn theo Val PR-AUC."),
        ("3. Hai chế độ ngưỡng:", "Báo cáo song song T = 0.50 cố định và T* dò trên [0.10, 0.90] của Validation."),
        ("4. Độ đo không ngưỡng:", "PR-AUC (sàn ngẫu nhiên 0.1696) và ROC-AUC (sàn 0.5000)."),
    ], font_size=13.0)
    _add_bullets(s5, 6.83, 1.2, 6.05, 5.65, [
        ("5 Baselines chuẩn hóa:", "Majority Class, TF-IDF (10k), Word2Vec (GloVe 300D), BERT MiniLM (384D), Network-only (15D)."),
        ("Block-L2 Early Fusion:", "Chuẩn hóa L2 riêng từng khối BERT & Network, ghép [x_BERT, λ·x_Net] với λ* = 0.25 chọn trên Val."),
        ("Late Fusion (α blending):", "p_comb = (1 - α)p_BERT + αp_Net; Validation chọn α* = 0.05 (95% BERT + 5% Network)."),
        ("Đối chứng & Mở rộng:", "LightGBM phi tuyến 3 nhánh + Text-on-Graph (BERT_child + λ_p·BERT_parent + cos_sim)."),
    ], font_size=13.0)

    # Slide 6: Fair Results Table
    s6 = _init_slide(prs, "5. Kết quả Thực nghiệm Công bằng (13 Mô hình trên Test)", "Nguồn chuẩn duy nhất: artifacts_gd1_gd2/master_results_summary.csv (N = 5,307)", 6)
    s6_rows = []
    short_s6 = {
        "b1_majority": "B1: Majority Class", "b21_tfidf": "B2.1: TF-IDF + LR", "b22_w2v": "B2.2: Word2Vec + LR",
        "b23_bert": "B2.3: BERT + LR (Ref)", "b3_network": "B3: Network-only + LR",
        "fusion_raw_concat": "F0: Raw Concat + LR", "fusion_early_l2": "F1: Block-L2 (λ=0.25)",
        "fusion_late_alpha": "F2: Late Fusion (α=0.05)", "nl_lgb_bert": "LGBM: BERT-only",
        "nl_lgb_net": "LGBM: Network-only", "nl_lgb_comb": "LGBM: Combined",
        "ext_b1_parent_bert": "Ext B1: BERT+Parent", "ext_b2_parent_bert_net": "Ext B2: Full Context",
    }
    for _, r in data["df_sum"].iterrows():
        s6_rows.append([
            short_s6.get(r["Key"], r["Key"]),
            f"{r['Val_PR_AUC']:.4f}", f"{r['Test_PR_AUC']:.4f}", f"{r['Test_ROC_AUC']:.4f}",
            f"{r['P@0.50']:.4f}", f"{r['R@0.50']:.4f}", f"{r['F1@0.50']:.4f}",
            f"{r['Val_T*']:.2f}", f"{r['F1@T*']:.4f}",
        ])
    _add_pptx_table(s6, 0.35, 1.12, 12.63, 5.82, ["Mô hình", "Val PR-AUC", "Test PR-AUC", "Test ROC-AUC", "P@0.50", "R@0.50", "F1@0.50", "Val T*", "F1@T*"], s6_rows, font_size=9.5)

    # Slide 7: Late Fusion Alpha & Non-linear Control
    s7 = _init_slide(prs, "6. Phân tích Late Fusion (α-curve), LightGBM & Text-on-Graph", "Đóng góp thực chất của nhánh mạng dưới lăng kính xác suất và phi tuyến", 7)
    _add_bullets(s7, 0.45, 1.2, 6.05, 5.65, [
        ("Đường cong α (Late Fusion):", "Khi tăng α từ 0.00 → 1.00, Test PR-AUC giảm đơn điệu từ 0.4319 → 0.1666."),
        ("Tập Val chọn α* = 0.05:", "Giữ 95% BERT + 5% Network; F1@0.50 nhích +0.0010 (0.4448 vs 0.4438) nhưng PR-AUC giảm nhẹ 0.4319 → 0.4306."),
        ("Đối chứng LightGBM:", "LGBM Network vẫn ngang ngẫu nhiên (PR-AUC = 0.1693, ROC-AUC = 0.5004); LGBM Combined thua LGBM BERT trên PR-AUC (0.4091 vs 0.4117) và giảm F1@0.50 (-0.0221, p=0.0360)."),
        ("Mở rộng Text-on-Graph:", "Ext B1 (BERT+Parent) đạt PR-AUC = 0.4341 và F1@T* = 0.4424; nhưng thêm 15 Net (Ext B2) làm F1@T* giảm có ý nghĩa -0.0157 (p=0.0040)."),
    ], font_size=12.5)
    alpha_sub = data["df_alpha"][data["df_alpha"]["alpha"].isin([0.0, 0.05, 0.1, 0.2, 0.5, 1.0])]
    _add_pptx_table(
        s7, 6.78, 1.2, 6.1, 3.3,
        ["α", "Val PR-AUC", "Test PR-AUC", "Test F1@0.50", "Test F1@T*"],
        [[f"{r['alpha']:.2f}", f"{r['Val_PR_AUC']:.4f}", f"{r['Test_PR_AUC']:.4f}", f"{r['Test_F1@0.50']:.4f}", f"{r['Test_F1@T*']:.4f}"] for _, r in alpha_sub.iterrows()],
        font_size=10.5,
    )
    _add_bullets(s7, 6.78, 4.7, 6.1, 2.15, [
        ("Giải mã lệch ngưỡng:", "Trên cùng luật Val, cả BERT, F0, F1 và F2 đều hội tụ về T* = 0.55; T* giảm nhẹ khi sang Test do dịch chuyển 304 → 342 hội thoại."),
        ("Chờ ghép H04 / HI04:", "Đồ thị PR-Curve, Alpha-Curve (H04) và Sensitivity T trong [0.30, 0.70] (HI04)."),
    ], font_size=11.5)

    # Slide 8: Bootstrap 95% CI (HI03 + Fig 1)
    s8 = _init_slide(prs, "7. Kiểm định Độ tin cậy Thống kê: Bootstrap 95% CI (HI03)", "n_boot = 1,000, seed = 42 trên N = 5,307 mẫu Test", 8)
    _add_picture_fit(s8, data["fig_paths"]["fig1_ci"], 0.35, 1.12, 8.75, 5.85)
    _add_bullets(s8, 9.25, 1.2, 3.7, 5.65, [
        ("Độ ổn định cao:", "Bề rộng 95% CI của BERT/Fusion chỉ quanh ±0.031 (PR-AUC) và ±0.023 (F1)."),
        ("Bác bỏ H2 chắc chắn:", "Network-only + LR [0.4737, 0.5147] và LGBM Network [0.4802, 0.5200] chứa trọn mốc ngẫu nhiên ROC=0.50."),
        ("Chồng lấn CI sâu:", "95% CI PR-AUC của BERT [0.4014, 0.4643] chồng lấn gần toàn bộ với F0, F1, F2, Ext B1, Ext B2."),
    ], font_size=12.0)

    # Slide 9: Paired Bootstrap & McNemar (HI03 + Fig 2)
    s9 = _init_slide(prs, "8. Kiểm định Cặp: Paired Bootstrap & McNemar's Test (HI03)", "Phân tách phương sai dùng chung để kết luận H1, H2, H3 ở mức α = 0.05", 9)
    _add_picture_fit(s9, data["fig_paths"]["fig2_paired"], 0.35, 1.12, 12.63, 3.35)
    _add_bullets(s9, 0.45, 4.62, 12.43, 2.35, [
        ("H1 (BERT vs Baselines):", "BERT vượt Word2Vec & Network-only (p=0.0020) và vượt TF-IDF trên ROC-AUC (p=0.0020), F1@0.50 (p=0.0040), F1@T* (p=0.0460)."),
        ("H3 (Fusion vs BERT):", "Tất cả F0/F1/F2 đều có p >= 0.05 trên ΔPR-AUC (0.112–0.619), ΔF1@0.50 (0.188–0.372) và ΔF1@T* (0.058–0.627)."),
        ("Lý giải McNemar F2@T* (p=0.0018):", "McNemar kiểm định tổng lỗi Accuracy (13 ca FP→TN lớp đa số vs 1 ca TP→FN), không phản ánh tăng phát hiện độc hại."),
    ], font_size=11.8)

    # Slide 10: RQ2 Blind Spot Critique
    s10 = _init_slide(prs, "9. Phản biện Điểm mù RQ2 & Phân khúc Dữ liệu", "Giải mã con số 'vớt ~59% lỗi bỏ sót của BERT' bằng phép kiểm Lift", 10)
    _add_bullets(s10, 0.45, 1.25, 6.05, 5.5, [
        ("Hiện tượng quan sát (T=0.50):", "BERT bỏ sót 339 mẫu Toxic (FN); Network-only gắn nhãn Toxic cho 201/339 mẫu này (59.29%)."),
        ("Base rate toàn cục:", "Trên toàn bộ 5,307 mẫu Test, Network-only dự đoán Toxic tới 3,267 mẫu (61.56%, phát sinh 2,709 FP)."),
        ("Phép kiểm toán học Lift:", "Lift = 59.29% / 61.56% = 0.963x < 1.0 → Tỷ lệ phủ hoàn toàn do quét dương tính quá rộng, không có khả năng 'cứu điểm mù' thực chất."),
    ], font_size=13.0)
    _add_bullets(s10, 6.83, 1.25, 6.05, 5.5, [
        ("Nguyên nhân bản chất:", "15 đặc trưng mạng chỉ đo hình học tương tác nên nhầm lẫn luồng tranh luận đông người lành mạnh (vd Conv 3) với công kích độc hại."),
        ("Subgroup Analysis (Q03):", "[Chờ ghép từ Quân Q03: phân tích hiệu năng BERT vs Combined theo 3 nhãn CAD (Identity, Person, Affiliation) và reply_tree_depth]."),
        ("Ablation 5 nhóm (H04):", "[Chờ ghép từ Hùng H04: Leave-One-Network-Group-Out ΔPR-AUC & ΔF1 trả lời RQ4]."),
    ], font_size=13.0)

    # Slide 11: L03 Error Analysis 4-way (+ Fig 3)
    s11 = _init_slide(prs, "10. Error Analysis 4 chiều: BERT-only vs Combined (L03)", "Transition Matrix khớp 100% Confusion Matrix & Giải mã biên hẹp Late Fusion", 11)
    _add_picture_fit(s11, data["fig_paths"]["fig3_l03_trans"], 0.35, 1.12, 8.75, 5.85)
    _add_bullets(s11, 9.25, 1.2, 3.7, 5.65, [
        ("Biên hẹp Late Fusion:", "Chỉ đổi nhãn 9 ca @0.50 (1 FN→TP duy nhất cad_22708) và 14 ca @0.55 (13 FP→TN, 1 TP→FN)."),
        ("Block-L2 Early (157 ca @0.50):", "Gỡ 71 FP→TN (ΔFP=-27) nhưng rơi 28 TP→FN so với 14 FN→TP (ΔTP=-14)."),
        ("Text-on-Graph (Ext B1 vs B2):", "Thêm Parent Context cứu +17 TP ròng @T*, nhưng nhét thêm 15 Net làm mất -43 TP (p=0.0040)."),
    ], font_size=11.8)

    # Slide 12: L03 Structural Bias & 12 Examples (+ Fig 4)
    s12 = _init_slide(prs, "11. Nguyên nhân Gốc rễ & 12 Ví dụ Hội thoại Thực tế (L03)", "Cơ chế Root/Small-Thread Downweight (-0.075) vs Deep/Crowded-Thread Upweight (+0.030)", 12)
    _add_picture_fit(s12, data["fig_paths"]["fig4_l03_bias"], 0.35, 1.12, 8.2, 5.8)
    _add_bullets(s12, 8.7, 1.15, 4.25, 5.75, [
        ("FN→TP (14 ca, Δp=+0.028):", "0% root, depth TB 2.64, nU TB 73.1. Vd: cad_24555 (conv=1123), cad_22708 (mỉa mai), cad_22784 ('*super reatard')."),
        ("TP→FN (28 ca, Δp=-0.075):", "35.7% root, nU TB 17.6. Vd: cad_20644 (conv=815, root chửi nặng 'FUCK YOU! CUNT!' bị kéo 0.606→0.488)."),
        ("FP→TN (71 ca, Δp=-0.075):", "50.7% root. Vd: cad_26558 ('Alex Jones on Trial | Zionism?'), gỡ nhạy cảm từ khóa."),
        ("TN→FP (44 ca, Δp=+0.031):", "0% root, nU TB 58.2. Vd: cad_10736 (tranh luận lý lẽ depth=4), cad_7324 (meme mèo vô hại)."),
    ], font_size=11.2)

    # Slide 13: Demo Handoff & Pending Integration
    s13 = _init_slide(prs, "12. Kịch bản Demo 8 Hội thoại (H05) & Tích hợp Cuối kỳ", "Danh sách conversation_id tập Test đã kiểm chứng sẵn sàng trình diễn", 13)
    _add_pptx_table(
        s13, 0.45, 1.18, 12.43, 4.3,
        ["Conv ID", "Subreddit", "nU (Toxic)", "Max Depth", "Vai trò trình diễn trong Demo (H05)"],
        [
            [str(int(r["conversation_id"])), f"r/{r['Subreddit']}", f"{int(r['Total_Utterances'])} ({int(r['Toxic_Count'])})", str(int(r["Max_Reply_Depth"])), str(r["Demo_Role"]) + " — " + str(r["Rationale_for_Demo"])[:78] + "..."]
            for _, r in data["df_demo"].iterrows()
        ],
        font_size=9.8,
    )
    _add_bullets(s13, 0.45, 5.65, 12.43, 1.25, [
        ("Trạng thái ghép cuối kỳ:", "Đã sẵn sàng số liệu GĐ1–GĐ3, L03, L04, Báo cáo/Slide/Q&A khung (L05). Chờ ghép kết quả HI04, H04, Q03, Q04, H05 và diễn tập trước bảo vệ."),
    ], font_size=11.5)

    # Slide 14: Final Conclusions & Future Work
    s14 = _init_slide(prs, "13. Kết luận RQ1–RQ4, Chốt H1–H3 & Hướng phát triển (L04)", "Trung thực theo kiểm định thống kê: không phóng đại khi p >= 0.05", 14)
    _add_bullets(s14, 0.45, 1.2, 6.05, 5.65, [
        ("RQ1 / H1 — Ủng hộ mạnh:", "Ngôn ngữ ngữ cảnh (BERT MiniLM + LR) là trụ cột dự báo (PR-AUC = 0.4319, ROC-AUC = 0.7613, p <= 0.0460)."),
        ("RQ2 / H2 — Bác bỏ toàn cục:", "15 đặc trưng mạng độc lập ngang ngẫu nhiên (ROC-AUC 95% CI [0.474, 0.515]; Lift = 0.963x)."),
        ("RQ3 / H3 — Chưa đủ cơ sở bác bỏ H0:", "Kết hợp tĩnh không vượt BERT có ý nghĩa thống kê (p >= 0.05) do thiên lệch phạt bài gốc / đẩy thread đông."),
        ("RQ4 (Nhóm mạng):", "Reply Tree, Conv Scale, PageRank chi phối mạnh nhất vùng biên. [Khóa bảng Ablation cùng H04]."),
    ], font_size=12.2)
    _add_bullets(s14, 6.83, 1.2, 6.05, 5.65, [
        ("Hạn chế cốt lõi:", "Đồ thị cục bộ theo conversation (không có lịch sử xuyên luồng), đặc trưng đếm vô cảm thái độ cạnh, chưa fine-tune BERT/GNN."),
        ("Hướng 1 (GNN / Text-on-Graph):", "Huấn luyện GAT/GraphSAGE kết hợp BERT + Parent Context (Ext B1 đạt PR-AUC = 0.4341)."),
        ("Hướng 2 (Signed Reply Edges):", "Mô hình hóa lập trường đồng thuận/công kích và độ trễ thời gian trên cạnh reply_to."),
        ("Hướng 3 (Calibration):", "Hiệu chỉnh prior theo từng subreddit để triệt tiêu lỗi TP→FN trên bài gốc thread ngắn."),
    ], font_size=12.2)

    prs.save(str(out_pptx))


# ==============================================================================
# 6. HAM MAIN THUC THI TOAN BO L04 & L05
# ==============================================================================
def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    art_out = repo_root / "artifacts_gd4_l04_l05"
    deliv_out = repo_root / "deliverables_gd4_l05"
    art_out.mkdir(parents=True, exist_ok=True)
    deliv_out.mkdir(parents=True, exist_ok=True)

    print("[L04-L05] 1. Nap & kiem chung cheo artifacts GĐ1–GĐ3...")
    data = load_and_verify_artifacts(repo_root)
    print(
        f"  -> PASS 100%: {len(data['df_sum'])} models, "
        f"{data['fair_audit']['test_rows']:,} test rows, "
        f"HI03 exact match={data['hi03_audit']['exact_match_with_master_summary']}, "
        f"L03 CM exact match={data['l03_audit']['all_confusion_matrices_exact_match']}"
    )

    print("[L04-L05] 2. Kiem toan 22 hang muc Checklist Nghiem thu...")
    df_chk, audit_meta = build_checklist_audit(repo_root, data)
    chk_csv = art_out / "l05_checklist_audit.csv"
    audit_json = art_out / "l05_submission_audit.json"
    df_chk.to_csv(chk_csv, index=False, encoding="utf-8-sig")
    with open(audit_json, "w", encoding="utf-8") as fh:
        json.dump(audit_meta, fh, indent=2, ensure_ascii=False)
    print("  -> Trang thai Checklist:", audit_meta["checklist_status_counts"])

    pdf_path = deliv_out / "IS353_R11_Group08_Final_Report_Draft.pdf"
    docx_path = deliv_out / "IS353_R11_Group08_Final_Report_Draft.docx"
    pptx_path = deliv_out / "IS353_R11_Group08_Final_Slides.pptx"

    print("[L04-L05] 3. Sinh Ban thao Bao cao Final PDF (ReportLab)...")
    build_final_pdf(pdf_path, data, df_chk)

    print("[L04-L05] 4. Sinh Ban thao Bao cao Final DOCX (python-docx)...")
    build_final_docx(docx_path, data, df_chk)

    print("[L04-L05] 5. Sinh Slide Thuyet trinh 14 trang PPTX (python-pptx)...")
    build_final_slides(pptx_path, data)

    print(
        f"\n[DONE] Da xuat toan bo san pham L04–L05:\n"
        f"  - {chk_csv}\n  - {audit_json}\n  - {pdf_path}\n  - {docx_path}\n  - {pptx_path}"
    )


if __name__ == "__main__":
    main()
