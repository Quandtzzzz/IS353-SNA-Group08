# IS353.R11 – Nhóm 08 | Đề tài B.9: Detecting Toxic Conversations Using Network and Language Signals

Repository lưu trữ mã nguồn, kết quả thực nghiệm chuẩn hóa và tài liệu báo cáo cho đề tài **Phát hiện hội thoại độc hại kết hợp tín hiệu Ngôn ngữ và Mạng tương tác** trên bộ dữ liệu Contextual Abuse Dataset (CAD).

## Cấu trúc thư mục
- `notebooks/03_SNA_Group08_GD1_GD2_Colab.ipynb`: Pipeline chuẩn hóa GĐ1 & GĐ2 (Data & Graph Leakage Audit, Unified Fair Comparison Protocol, 5 Baselines, Early/Late Fusion, LightGBM Control & Text-on-Graph Extension).
- `artifacts_gd1_gd2/`: Toàn bộ ma trận đặc trưng (`feature_matrices.npz`), embeddings (`bert_embeddings.npz`, `w2v_embeddings.npz`), xác suất dự đoán (`master_val_predictions.csv`, `master_test_predictions.csv`) và bảng tổng hợp (`master_results_summary.csv`) phục vụ chạy song song GĐ3–GĐ4.
- `reports/`: Báo cáo chi tiết Giai đoạn 1 (Kiểm toán dữ liệu & Nguyên tắc công bằng) và Giai đoạn 2 (Baselines & Kết hợp có nguyên tắc).
- `data/`: Dữ liệu gốc `cad.csv`.
- `docs/`: Đề cương mở rộng và bảng phân công kế hoạch Final.

## Tóm tắt kết quả chính (Tập Test: 5,307 mẫu | Tỷ lệ độc hại: 16.96%)
- **Toàn vẹn dữ liệu:** Đã làm rõ 885 mẫu loại trừ (`exclude_bot`, `exclude_lang`, `exclude_image`), giữ sạch `23,414` mẫu (`13,582` Train / `4,525` Val / `5,307` Test) với `0` giao cắt `conversation_id` giữa các tập.
- **Language Baselines (RQ1):** `BERT MiniLM + LR` đạt `Test PR-AUC = 0.4319`, `ROC-AUC = 0.7613`, `F1@0.50 = 0.4438`.
- **Network-only (RQ2):** `15 Graph Features + LR` đạt `Test PR-AUC = 0.1666`, `ROC-AUC = 0.4944` (tỷ lệ phủ lỗi BERT 59.29% gần sát tỷ lệ đoán dương tính toàn cục 61.56%, `Lift = 0.963x`).
- **Principled Fusion (RQ3):** `Late Fusion (α=0.05)` đạt `Test PR-AUC = 0.4306`, `F1@0.50 = 0.4448`; mở rộng `Text-on-Graph (BERT + Parent Context)` đạt `Test PR-AUC = 0.4341` (và `0.4357` khi thêm 15 đặc trưng mạng).

## Hướng dẫn tiếp tục Giai đoạn 3 (Dành cho nhóm)
1. Pull nhánh `main` về máy để lấy sẵn thư mục `artifacts_gd1_gd2/`.
2. Tạo nhánh riêng theo mã công việc:
   - **Hiếu (`HI03`, `HI04`):** `git checkout -b feature/hi03-stats-sensitivity` (dùng `master_test_predictions.csv` & `master_val_predictions.csv` chạy Bootstrap 95% CI, McNemar's Test và biểu đồ độ nhạy ngưỡng).
   - **Lâm (`L03`):** `git checkout -b feature/l03-error-analysis` (dùng `master_test_predictions.csv` chạy Error Analysis 4 chiều `FN→TP`, `TP→FN`, `FP→TN`, `TN→FP`).
   - **Hùng (`H04`, `H05`):** `git checkout -b feature/h04-ablation-demo` (dùng `feature_matrices.npz` chạy Ablation Study 5 nhóm đặc trưng mạng & dựng Demo).
   - **Quân (`Q03`, `Q04`):** `git checkout -b feature/q03-subgroup-final` (dùng `master_test_predictions.csv` phân tích Subgroup theo 3 nhãn CAD & độ sâu hội thoại, sau đó gộp Notebook Final).