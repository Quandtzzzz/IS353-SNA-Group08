# -*- coding: utf-8 -*-
"""
IS353.R11 - Nhom 08 | De tai B.9: Detecting Toxic Conversations Using Network and Language Signals
Cong viec L05 (Giai doan 4): Kiem tra muc do san sang & dong goi goi ZIP nop cuoi ky.

Su dung:
- python scripts/l05_package_submission.py --dry-run
- python scripts/l05_package_submission.py --output IS353_R11_Group08_Final_Package.zip
- python scripts/l05_package_submission.py --output final.zip --strict
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd


READY_REQUIRED_PATHS = [
    ("Bao cao Final PDF (Ban thao L05)", "deliverables_gd4_l05/IS353_R11_Group08_Final_Report_Draft.pdf"),
    ("Bao cao Final DOCX (Ban thao L05)", "deliverables_gd4_l05/IS353_R11_Group08_Final_Report_Draft.docx"),
    ("Slide Thuyet trinh PPTX (L05)", "deliverables_gd4_l05/IS353_R11_Group08_Final_Slides.pptx"),
    ("Bo Q&A Phan bien (L05)", "reports/GD4_L05_QA_Defense_Bank.md"),
    ("Thao luan & Ket luan L04", "reports/GD4_L04_Discussion_Conclusion_Limitations.md"),
    ("Bao cao Master Markdown L05", "reports/GD4_L05_Final_Report_Master.md"),
    ("Checklist Audit CSV", "artifacts_gd4_l04_l05/l05_checklist_audit.csv"),
    ("Checklist Audit JSON", "artifacts_gd4_l04_l05/l05_submission_audit.json"),
    ("Artifacts GĐ1-GĐ2", "artifacts_gd1_gd2/master_results_summary.csv"),
    ("Artifacts GĐ3-HI03", "artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv"),
    ("Artifacts GĐ3-L03", "artifacts_gd3_l03/l03_curated_12_examples_early_l2.csv"),
]

TEAMMATE_FINAL_PATHS = [
    ("Notebook Final (Q04)", "notebooks/SNA_Group08_Final.ipynb"),
    ("Demo App (H05)", "demo_app.py"),
]

PACKAGE_INCLUDE_DIRS = [
    "deliverables_gd4_l05",
    "reports",
    "artifacts_gd1_gd2",
    "artifacts_gd3_hi03",
    "artifacts_gd3_l03",
    "artifacts_gd4_l04_l05",
    "figures",
    "notebooks",
    "scripts",
]


def inspect_readiness(repo_root: Path) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str, bool]], dict[str, int]]:
    ready_status = [(label, rel, (repo_root / rel).exists()) for label, rel in READY_REQUIRED_PATHS]
    teammate_status = [(label, rel, (repo_root / rel).exists()) for label, rel in TEAMMATE_FINAL_PATHS]

    chk_path = repo_root / "artifacts_gd4_l04_l05" / "l05_checklist_audit.csv"
    chk_counts: dict[str, int] = {}
    if chk_path.exists():
        df_chk = pd.read_csv(chk_path)
        chk_counts = {str(k): int(v) for k, v in df_chk["Trang_Thai"].value_counts().items()}
    return ready_status, teammate_status, chk_counts


def create_zip_package(repo_root: Path, out_zip: Path) -> int:
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_dir in PACKAGE_INCLUDE_DIRS:
            d = repo_root / rel_dir
            if not d.exists():
                continue
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    zf.write(fp, fp.relative_to(repo_root))
                    count += 1
        for top_file in ["README.md", "demo_app.py"]:
            fp = repo_root / top_file
            if fp.exists():
                zf.write(fp, fp.relative_to(repo_root))
                count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiem tra san sang & dong goi ZIP nop bai IS353.R11 Nhom 08.")
    parser.add_argument("--dry-run", action="store_true", help="Chi kiem tra trang thai san sang, khong tao file ZIP.")
    parser.add_argument("--output", type=str, default="IS353_R11_Group08_Final_Package.zip", help="Duong dan file ZIP dau ra.")
    parser.add_argument("--strict", action="store_true", help="Bao loi exit code != 0 neu con thieu file cua dong doi (Q04/H05).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    ready_status, teammate_status, chk_counts = inspect_readiness(repo_root)

    print("=== [L05 SUBMISSION AUDIT] SAN PHAM CUA LAM (GD1-GD4) ===")
    missing_ready = 0
    for label, rel, ok in ready_status:
        tag = "READY" if ok else "MISSING"
        if not ok:
            missing_ready += 1
        print(f"  [{tag:7s}] {label:38s} -> {rel}")

    print("\n=== [CHO DONG DOI MERGE] SAN PHAM PHU THUOC (Q04 / H05) ===")
    missing_team = 0
    for label, rel, ok in teammate_status:
        tag = "READY" if ok else "PENDING"
        if not ok:
            missing_team += 1
        print(f"  [{tag:7s}] {label:38s} -> {rel}")

    if chk_counts:
        print(f"\n=== [CHECKLIST NGHIEM THU (22 MUC)] ===\n  {chk_counts}")

    if missing_ready > 0:
        print(f"\n[ERROR] Thieu {missing_ready} tep L04-L05 bat buoc. Hay chay scripts/l04_l05_build_final_deliverables.py truoc.")
        return 1

    if args.strict and missing_team > 0:
        print(f"\n[STRICT FAIL] Con {missing_team} tep cua dong doi (Q04/H05) chua co mat tren nhanh hien tai.")
        return 2

    if args.dry_run:
        print("\n[DRY-RUN] Da kiem tra xong. San sang dong goi khi du merge tu dong doi (hoac chay khong co --dry-run de dong goi snapshot hien tai).")
        return 0

    out_zip = Path(args.output)
    if not out_zip.is_absolute():
        out_zip = repo_root / out_zip
    n_files = create_zip_package(repo_root, out_zip)
    print(f"\n[DONE] Da dong goi {n_files} tep vao: {out_zip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
