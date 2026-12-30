# IS353.R11 — Nhóm 08 | Detecting Toxic Conversations Using Network and Language Signals

Đồ án cuối kỳ môn **Phân tích Mạng Xã hội (`IS353.R11`)** — Đề tài **B.9**: đánh giá một cách công bằng vai trò của tín hiệu ngôn ngữ (`BERT`, `TF-IDF`, `Word2Vec`) và tín hiệu cấu trúc đồ thị tương tác (15 đặc trưng mạng) trong bài toán phát hiện bình luận độc hại trên bộ dữ liệu **CAD (Contextual Abuse Dataset)**.

---

## Thành viên nhóm

| Thành viên | MSSV / GitHub | Phụ trách chính |
| :--- | :--- | :--- |
| **Võ Hồ Trung Quân** | `23521273` · `@Quandtzzzz` | Kiểm toán dữ liệu & đồ thị (`Q01`), Baselines (`Q02`), Subgroup Analysis (`Q03`), Đóng gói repo (`Q04`), Báo cáo phần Data/Protocol/Subgroup (`Q05`) |
| **Trần Đình Trung Hiếu** | `23520494` | Giao thức so sánh công bằng (`HI01`), TF-IDF & Word2Vec & BERT (`HI02`), Kiểm định thống kê Bootstrap/McNemar (`HI03`), Báo cáo phần Baselines/Thống kê (`HI05`) |
| **Lê Thanh Hùng** | — | Fusion có nguyên tắc & LightGBM (`H01–H03`), Ablation Study 5 nhóm đặc trưng mạng & biểu đồ 300 DPI (`H04`), Báo cáo phần Method/Ablation |
| **Lâm** | `@Lamdv1504` | Fairness Audit (`L02`), Error Analysis 4 chiều & Case Studies (`L03`), Thảo luận & Tổng hợp báo cáo Final (`L04–L05`) |

---

## Cấu trúc thư mục

```text
IS353-SNA-Group08/
├── artifacts_gd1_gd2/          # Kết quả chuẩn hóa GĐ1-GĐ2 (CSV, JSON, ma trận đặc trưng .npz)
├── artifacts_gd3_hi03/         # Kết quả kiểm định Bootstrap 95% CI, McNemar, Paired Bootstrap
├── artifacts_gd3_l03/          # Ma trận chuyển dịch lỗi 4 chiều, mẫu đảo nhãn & 12 case studies
├── artifacts_gd3_q03/          # Kết quả phân tích phân khúc theo 4 lát cắt & Bootstrap
├── artifacts_gd3_h04/          # Kết quả Ablation Study 5 nhóm mạng & quét trọng số α
├── data/
│   └── cad.csv                 # Bộ dữ liệu Contextual Abuse Dataset (26,550 dòng gốc)
├── docs/                       # Mini-Proposal & file kế hoạch quản lý đồ án
├── figures/                    # Bộ biểu đồ báo cáo chuẩn 300 DPI (từ các notebook & script)
├── notebooks/
│   ├── 03_SNA_Group08_GD1_GD2_Colab.ipynb   # Kiểm toán dữ liệu, 5 Baselines, Fusion & Ext B1/B2
│   ├── 04_HI03_Statistical_Reliability.ipynb # Bootstrap 95% CI, McNemar & Paired Bootstrap
│   ├── 05_L03_Error_Analysis.ipynb           # Error Analysis 4 chiều & hồ sơ cấu trúc mạng
│   ├── 06_Q03_Subgroup_Analysis.ipynb        # Phân tích phân khúc theo 4 lát cắt & Bootstrap
│   └── 07_H04_Ablation_Charts.ipynb          # Ablation 5 nhóm mạng & 4 biểu đồ 300 DPI
├── scripts/
│   ├── hi03_statistical_reliability.py       # Pipeline tái lập HI03 (đường dẫn tương đối)
│   ├── l03_error_analysis.py                 # Pipeline tái lập L03 (đường dẫn tương đối)
│   └── error_analysis_utils.py               # Hàm tiện ích phân tích lỗi & vẽ biểu đồ
├── requirements.txt
└── README.md
```

---

## Kiểm toán dữ liệu & giao thức đánh giá

* **Kiểm toán tách tập (`data/cad.csv`):** `26,550` dòng gốc → còn `24,299` sau làm sạch văn bản/nhãn → loại `885` mẫu không thuộc 3 split chuẩn (`exclude_bot: 568`, `exclude_lang: 316`, `exclude_image: 1`) → **`23,414` mẫu hợp lệ**:
  * **Train:** `13,582` mẫu (`2,399` Toxic — `17.66%`)
  * **Validation:** `4,525` mẫu (`795` Toxic — `17.57%`)
  * **Test:** `5,307` mẫu (`900` Toxic — `16.96%`, `342` cuộc hội thoại)
* **Chống rò rỉ đồ thị:** Giao cắt `conversation_id` giữa Train/Val/Test đều bằng **`0`** (`DISJOINT_ZERO_OVERLAP`); đồ thị tương tác và bảng chuẩn hóa (`StandardScaler`) dựng độc lập theo từng split.
* **Khóa giao thức công bằng (`RANDOM_STATE = 42`):** Dùng chung lưới `C ∈ [0.01, 0.1, 0.5, 1.0, 5.0]`, `class_weight='balanced'`; siêu tham số (`C`, `λ`, `α`) và ngưỡng `T*` chọn duy nhất trên Validation; báo cáo song song `PR-AUC`, `ROC-AUC`, `T = 0.50` và `Val T*`.

---

## Tóm tắt kết quả chính (Tập Test: N = 5,307)

| Mô hình | Val PR-AUC | Test PR-AUC | Test ROC-AUC | F1@0.50 | Val T* | F1@T* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Majority Class | 0.1757 | 0.1696 | 0.5000 | 0.0000 | 0.50 | 0.0000 |
| Baseline 2.1: TF-IDF + LR | 0.4385 | 0.4089 | 0.7128 | 0.4087 | 0.49 | 0.4110 |
| Baseline 2.2: Word2Vec + LR | 0.3261 | 0.2997 | 0.6891 | 0.3767 | 0.48 | 0.3791 |
| **Baseline 2.3: BERT MiniLM + LR (Ref)** | **0.4524** | **0.4319** | **0.7613** | **0.4438** | **0.55** | **0.4374** |
| Baseline 3: Network-only (15D) + LR | 0.1936 | 0.1666 | 0.4944 | 0.2678 | 0.36 | 0.2850 |
| Fusion 0 (Ref): Raw Concat + LR | 0.4569 | 0.4290 | 0.7585 | 0.4386 | 0.55 | 0.4352 |
| Fusion 1: Block-L2 Early (`λ = 0.25`) + LR | 0.4586 | 0.4306 | 0.7594 | 0.4399 | 0.55 | 0.4348 |
| Fusion 2: Late Fusion (`α = 0.05`) | 0.4524 | 0.4306 | 0.7610 | **0.4448** | 0.55 | 0.4392 |
| Non-linear (LightGBM): BERT-only | 0.4583 | 0.4117 | 0.7512 | 0.3817 | 0.27 | 0.4313 |
| Non-linear (LightGBM): Network-only | 0.2113 | 0.1693 | 0.5004 | 0.2661 | 0.49 | 0.2702 |
| Non-linear (LightGBM): Combined | 0.4544 | 0.4091 | 0.7491 | 0.3596 | 0.31 | 0.4341 |
| Ext B1: BERT + Parent Context + LR | 0.4598 | 0.4341 | 0.7611 | 0.4417 | 0.53 | **0.4424** |
| **Ext B2: BERT + Parent + 15 Net + LR** | **0.4582** | **0.4357** | **0.7593** | **0.4364** | **0.57** | **0.4268** |

### Phát hiện cốt lõi

1. **Ở mức toàn cục (`HI03`, `n_boot = 1,000`, `seed = 42`):** Các cơ chế kết hợp và mở rộng chưa cho thấy cải thiện có ý nghĩa thống kê về `PR-AUC` so với `BERT-only` (`0.4319`, `95% CI: [0.4014, 0.4643]`); `Ext B2` đạt `0.4357` (`95% CI: [0.4056, 0.4674]`, `Δ = +0.0037`, `p = 0.2577`).
2. **Ở nhánh hội thoại sâu (`Q03`, `depth >= 3`, `N = 1,542`):** `Ext B1` (`0.4633`, `Δ = +0.0092`, `p = 0.002`) và `Ext B2` (`0.4709`, `Δ = +0.0168`, `95% CI: [+0.0058, +0.0285]`, `p < 0.001`) vượt trội đáng kể so với `BERT-only` (`0.4541`). Ngược lại, ở bình luận gốc (`depth = 0`, `N = 423`), tín hiệu mạng tĩnh gây nhiễu (`Ext B2`: `0.3969`, `Δ = -0.0139`).
3. **Ablation 5 nhóm đặc trưng mạng (`H04`):** Trên `Ext B2`, bỏ bất kỳ nhóm nào trong 5 nhóm (`Degree`, `PageRank`, `Dyadic`, `Reply Tree`, `Conv Scale`) đều làm giảm `Test PR-AUC` toàn cục (`-0.0030` đến `-0.0046`) lẫn nhánh sâu (`-0.0049` đến `-0.0084`). Bỏ cả 15 đặc trưng mạng (`Ext B1`) làm giảm `-0.0076` trên nhánh sâu.
4. **Phân tích lỗi 4 chiều (`L03`, `T = 0.50`):** `Late Fusion (α = 0.05)` đổi nhãn `9` mẫu (`1 FN→TP`, `0 TP→FN`, `5 FP→TN`, `3 TN→FP`); `Block-L2 Early Fusion` đổi nhãn `157` mẫu (`14 FN→TP`, `28 TP→FN`, `71 FP→TN`, `44 TN→FP`), thể hiện rõ xu hướng kéo giảm xác suất ở bình luận gốc/thread nhỏ và đẩy tăng ở nhánh sâu/thread đông người.

---

## Hướng dẫn tái lập kết quả (Python 3.11)

Toàn bộ 5 notebook trong `notebooks/` đã lưu sẵn output và biểu đồ để xem trực tiếp trên GitHub. Nếu muốn chạy lại phần phân tích GĐ3 từ các artifact chuẩn hóa (chạy cục bộ, không cần GPU):

```bash
pip install -r requirements.txt

# Tái lập kiểm định thống kê (HI03)
python scripts/hi03_statistical_reliability.py

# Tái lập phân tích lỗi 4 chiều & 12 ví dụ hội thoại (L03)
python scripts/l03_error_analysis.py
```

Để tái lập từ dữ liệu gốc GĐ1–GĐ2 hoặc chạy lại `Q03`/`H04`, mở các notebook tương ứng (`03`, `06`, `07`) trên Google Colab (T4 GPU cho `03`) và chạy **Runtime → Run all**.

---

## Ghi chú phạm vi nộp cuối kỳ

* Phân tích độ nhạy theo hệ số `C` và ngưỡng `T` được tổng hợp trực tiếp trong báo cáo cuối kỳ từ log `Val Grid`, hai ngưỡng `T = 0.50` / `Val T*` và đường cong `α` đã lưu trong `03_SNA_Group08_GD1_GD2_Colab.ipynb` & `artifacts_gd1_gd2/`.
* Phần minh họa định tính trong báo cáo và slide sử dụng trực tiếp bộ 12 ví dụ thực tế và danh sách 8 cuộc hội thoại tiêu biểu trong `artifacts_gd3_l03/`.
