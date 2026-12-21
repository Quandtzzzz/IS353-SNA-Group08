# IS353.R11 — Social Network Analysis (Group 08)

## Phát hiện Nội dung Độc hại trên Mạng Xã Hội: Kết hợp Ngữ nghĩa Văn bản, Ngữ cảnh Hội thoại & Cấu trúc Đồ thị Tương tác

Kho lưu trữ mã nguồn, kết quả thực nghiệm và gói tái lập (**Reproducibility Package**) cho đồ án cuối kỳ môn **Phân tích Mạng Xã Hội (IS353.R11)** — Nhóm 08.

---

## 1. Thành viên Nhóm 08 & Phân công Chính

| Thành viên | Phụ trách Chính |
| :--- | :--- |
| **Quân** | Dữ liệu & Kiểm toán rò rỉ (GĐ1), Quy trình thực nghiệm (GĐ2), Subgroup Analysis (`Q03`), Đóng gói & Kiểm toán Repo (`Q04`, `Q05`) |
| **Hiếu** | Baselines & Luật công bằng `HI01` (GĐ2), Kiểm định Thống kê Toàn cục (`HI03`: Bootstrap 95% CI, McNemar) & Độ nhạy ngưỡng (`HI04`) |
| **Hùng** | Phương pháp Mở rộng Hướng B (GĐ2), Ablation Study 5 nhóm đặc trưng mạng (`H04`), Ứng dụng Demo Streamlit (`H05`) |
| **Lâm** | Phân tích Lỗi 4 chiều & Hội thoại Mẫu (`L03`), Tổng biên tập Báo cáo Final, Slide thuyết trình & Kịch bản Q&A (`L04`, `L05`) |

---

* **Dữ liệu & Kiểm toán (GĐ1):** Bộ dữ liệu Contextual Abuse Dataset (`data/cad.csv`) sau làm sạch gồm **`23,414` bình luận** (`13,582` Train / `4,525` Validation / `5,307` Test). Áp dụng chia tách không rò rỉ đồ thị (**`0%` Graph Leakage**), chuẩn hóa ID `clean_reddit_id` (khớp bình luận cha `>90%`) và cố định **`RANDOM_STATE = 42`** xuyên suốt toàn bộ thực nghiệm.
* **Hệ thống 13 Mô hình / 4 Tầng (GĐ2):** Đánh giá theo quy chuẩn `HI01` (dò ngưỡng $T^*$ trên Validation, khóa cứng mang sang Test, lấy **`PR-AUC`** làm thước đo chính):
  * **`BERT-only` (Xương sống):** `Test PR-AUC = 0.4319`
  * **`Network-only` (15 đặc trưng mạng tĩnh):** `Test PR-AUC = 0.1666`
  * **`Late Fusion` ($\alpha^* = 0.05$):** `Test PR-AUC = 0.4306` *(lao dốc đơn điệu khi tăng $\alpha > 0.05$)*
  * **`Ext B1` (`BERT + Parent Context`):** `Test PR-AUC = 0.4341` | **`F1@T* = 0.4424`** *(Cao nhất toàn bảng)*
  * **`Ext B2` (`BERT + Parent Context + 15 Net`):** **`Test PR-AUC = 0.4357`** *(Cao nhất toàn bảng)* | `F1@T* = 0.4268`
* **4 Phát hiện Chuyên sâu (GĐ3):**
  1. **`HI03` (Kiểm định Toàn cục):** Trên toàn bộ `5,307` mẫu Test, các mô hình văn bản vượt xa `Network-only` ($p < 0.001$). Tuy nhiên, mức tăng `+0.0038` của `Ext B2` so với `BERT-only` chưa đạt ý nghĩa thống kê toàn cục ($p \ge 0.25$).
  2. **`Q03` (Subgroup Analysis — 4 lát cắt):** Giải mã nguyên nhân bị pha loãng toàn cục: đặc trưng đồ thị gây nhiễu ở bình luận gốc (`depth = 0`: `-0.0148`, $p = 0.006$), nhưng **thắng áp đảo ở nhánh hội thoại sâu (`depth >= 3`) với `PR-AUC = 0.4709` (`+0.0168`, $p < 0.001$)**. Đồng thời phát hiện điểm mù `FPR ~44%–50%` ở nhóm `CounterSpeech` và `Slur`.
  3. **`H04` (Ablation Study — 5 nhóm mạng):** Trên `Ext B2`, cả `5/5` nhóm đặc trưng mạng đều đóng góp dương khi kết hợp cùng ngữ cảnh bình luận cha, dẫn đầu là **`Degree` (`-0.0046`)** và **`Conv Scale` (`-0.0041`)**.
  4. **`L03` (Error Analysis 4 chiều):** Tại ngưỡng $T^*$, `Ext B1` thiên về bắt sót (cứu ròng **`+17` ca độc hại**: `33 FN→TP` vs `16 TP→FN`), trong khi `Ext B2` thiên về dập báo động giả (giảm ròng **`-102` ca FP**: `125 FP→TN` vs `23 TN→FP`).

---

## 3. Cấu trúc Thư mục (Repository Structure)

```text
IS353-SNA-Group08/
├── data/
│   └── cad.csv                                      # Dữ liệu gốc Contextual Abuse Dataset
├── notebooks/
│   ├── 03_SNA_Group08_GD1_GD2_Colab.ipynb           # GĐ1 & GĐ2: Kiểm toán dữ liệu & Huấn luyện 13 mô hình
│   ├── 04_HI03_Statistical_Reliability.ipynb        # GĐ3 (HI03): Gọi script Bootstrap 95% CI & McNemar
│   ├── 05_L03_Error_Analysis.ipynb                  # GĐ3 (L03): Gọi script Chuyển dịch lỗi 4 chiều & Case studies
│   ├── 06_Q03_Subgroup_Analysis.ipynb               # GĐ3 (Q03): Tự chứa — Phân tích 4 lát cắt & Paired Bootstrap
│   └── 07_H04_Ablation_Charts.ipynb                 # GĐ3 (H04): Tự chứa — Ablation 5 nhóm mạng & 4 biểu đồ 300 DPI
├── scripts/
│   ├── hi03_statistical_reliability.py              # Lõi tính toán kiểm định thống kê (HI03)
│   ├── l03_error_analysis.py                        # Lõi phân tích lỗi 4 chiều (L03)
│   └── error_analysis_utils.py                      # Hàm tiện ích trích xuất hội thoại mẫu
├── artifacts_gd1_gd2/                               # Embeddings (.npz), master_val/test_predictions.csv & bảng tổng hợp
├── artifacts_gd3_hi03/                              # Kết quả 95% CI, McNemar & Paired Bootstrap toàn cục
├── artifacts_gd3_l03/                               # Bảng chuyển dịch lỗi, 12 ca mẫu & file bàn giao Demo (8 hội thoại)
├── artifacts_gd3_q03/                               # 7 bảng CSV phân tích phân khúc & kiểm định bootstrap theo lát cắt
├── artifacts_gd3_h04/                               # Bảng Ablation 3 nhánh, quét alpha & CI đồng bộ với HI03
├── figures/                                         # 13 biểu đồ chất lượng cao (300 DPI) phục vụ Báo cáo & Slide
├── reports/                                         # 6 báo cáo chi tiết Markdown cho GĐ1, GĐ2 và 4 mảng GĐ3
├── docs/                                            # Mini Proposal & Kế hoạch dự án (Excel Checklist)
├── app_demo.py                                      # Ứng dụng Demo trực quan hóa bằng Streamlit (GĐ4)
├── requirements.txt                                 # Danh sách thư viện Python cần thiết
└── README.md                                        # Tài liệu hướng dẫn tái lập dự án
```

*(Lưu ý tổ chức mã nguồn: `06_Q03` và `07_H04` là notebook tự chứa; `04_HI03` và `05_L03` tách lõi xử lý ra thư mục `scripts/` để tối ưu chạy dòng lệnh và tái sử dụng.)*

---

## 4. Hướng dẫn Cài đặt & Tái lập Kết quả (Reproducibility)

### Bước 1: Cài đặt môi trường

Yêu cầu **Python 3.9+**. Cài đặt các thư viện cần thiết từ thư mục gốc của dự án:

```bash
pip install -r requirements.txt
```

Toàn bộ thực nghiệm được khóa ngẫu nhiên bằng **`RANDOM_STATE = 42`**.

1. **GĐ1 & GĐ2 (Huấn luyện & Xuất dự đoán chuẩn):**
   * Chạy `notebooks/03_SNA_Group08_GD1_GD2_Colab.ipynb` *(khuyến nghị chạy trên Google Colab GPU nếu trích xuất lại BERT embeddings; nếu dùng lại file cache trong `artifacts_gd1_gd2/` thì có thể chạy thẳng các bước GĐ3 trên CPU)*.
2. **GĐ3 (4 nhánh phân tích độc lập — đọc từ `artifacts_gd1_gd2/`):**
   * Chạy `notebooks/04_HI03_Statistical_Reliability.ipynb` (hoặc chạy trực tiếp `python scripts/hi03_statistical_reliability.py`).
   * Chạy `notebooks/05_L03_Error_Analysis.ipynb` (hoặc chạy trực tiếp `python scripts/l03_error_analysis.py`).
   * Chạy `notebooks/06_Q03_Subgroup_Analysis.ipynb`.
   * Chạy `notebooks/07_H04_Ablation_Charts.ipynb`.

### Bước 3: Khởi chạy Ứng dụng Demo Streamlit (GĐ4)

Ứng dụng Demo đọc trực tiếp từ `artifacts_gd1_gd2/master_test_predictions.csv` và `artifacts_gd3_l03/l03_demo_conversations_handoff.csv` để đảm bảo số liệu hiển thị khớp 100% với báo cáo:

```bash
streamlit run app_demo.py
```