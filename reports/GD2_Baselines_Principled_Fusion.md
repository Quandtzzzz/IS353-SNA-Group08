# BÁO CÁO GIAI ĐOẠN 2: THỰC NGHIỆM BASELINES CÔNG BẰNG & KẾT HỢP CÓ NGUYÊN TẮC

**Đề tài:** B.9. Detecting Toxic Conversations Using Network and Language Signals\
**Môn học:** Mạng xã hội – IS353.R11 (Nhóm 08)\
**Mục tiêu giai đoạn:** Huấn luyện lại toàn bộ 5 mô hình Baseline theo đúng bộ luật công bằng Giai đoạn 1; triển khai 3 cơ chế kết hợp có nguyên tắc (kèm đối chứng phi tuyến) để kiểm định khoa học các giả thuyết **H1, H2, H3** và trả lời **RQ1, RQ2, RQ3**.

---

## 1. Thiết kế Thực nghiệm Giai đoạn 2

Toàn bộ thực nghiệm được thực thi tập trung trên 1 pipeline duy nhất (`03_SNA_Group08_GD1_GD2_Colab.ipynb`) trên tập `Train` (`13,582`), tinh chỉnh tham số/ngưỡng trên `Validation` (`4,525`) và đánh giá một lần duy nhất trên `Test` (`5,307` mẫu — `4,407` Không độc hại, `900` Độc hại):

1. **Nhóm Baseline chuẩn hóa (5 mô hình):**
   * *Baseline 1 (Majority Class):* Mức sàn dự đoán lớp đa số (`0`).
   * *Baseline 2.1 (TF-IDF + LR):* 10,000 đặc trưng unigram & bigram (`sublinear_tf=True`, `min_df=3`).
   * *Baseline 2.2 (Word2Vec + LR):* Trung bình vector nhúng từ tĩnh GloVe 300 chiều (`en_core_web_md`).
   * *Baseline 2.3 (BERT MiniLM + LR):* Vector nhúng ngữ cảnh câu 384 chiều (`all-MiniLM-L6-v2`).
   * *Baseline 3 (Network-only + LR):* 15 đặc trưng cấu trúc đồ thị tương tác `speaker–reply_to` chia làm 5 nhóm chức năng, dựng độc lập từng split và chuẩn hóa `StandardScaler` trên Train.
2. **Nhóm Phương pháp Kết hợp có Nguyên tắc (Principled Fusion — 4 thiết lập):**
   * *Fusion 0 (Raw Concatenation — Đối chiếu Midterm 2):* Ghép thẳng vector BERT (384D) và 15 đặc trưng mạng đã chuẩn hóa (`399D`) dưới cùng luật công bằng.
   * *Fusion 1 (Block-Balanced Early Fusion — L2 + $\lambda$):* Chuẩn hóa L2 riêng khối BERT và khối Network để cân bằng độ lớn giữa không gian 384 chiều và 15 chiều, sau đó ghép $[\hat{x}_{\text{BERT}},\, \lambda \cdot \hat{x}_{\text{Net}}]$ với $\lambda \in \{0.1, 0.25, 0.5, 1.0\}$ chọn trên Validation.
   * *Fusion 2 (Principled Late Fusion — Probability Blending $\alpha$):* Kết hợp xác suất dự đoán từ hai nhánh độc lập $p_{\text{comb}} = (1 - \alpha)\,p_{\text{BERT}} + \alpha\,p_{\text{Net}}$ bằng cách quét $\alpha \in [0.00, 1.00]$ (bước `0.05`) trên Validation.
   * *Đối chứng phi tuyến (`LightGBM`):* Huấn luyện cùng bộ luật (có `early_stopping=40` trên Validation) cho cả 3 nhánh `BERT-only`, `Network-only` và `Combined` nhằm kiểm tra xem tương tác phi tuyến giữa đặc trưng ngôn ngữ và mạng có tạo cải thiện vượt trội so với bộ phân loại tuyến tính hay không.

---

## 2. Bảng Tổng hợp Kết quả Thực nghiệm Công bằng (Tập Test: 5,307 mẫu)

| Mô hình | Cấu hình chọn trên Val | Test PR-AUC | Test ROC-AUC | P @ 0.50 | R @ 0.50 | F1 @ 0.50 | Val $T^*$ | P @ $T^*$ | R @ $T^*$ | F1 @ $T^*$ | Acc @ $T^*$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1: Majority Class** | `most_frequent` | 0.1696 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.50 | 0.0000 | 0.0000 | 0.0000 | 0.8304 |
| **Baseline 2.1: TF-IDF + LR** | `C=1.0, balanced` | 0.4089 | 0.7128 | 0.3609 | 0.4711 | 0.4087 | 0.49 | 0.3552 | 0.4878 | 0.4110 | 0.7630 |
| **Baseline 2.2: Word2Vec + LR** | `C=0.1, balanced` | 0.2997 | 0.6891 | 0.2782 | 0.5833 | 0.3767 | 0.48 | 0.2684 | 0.6456 | 0.3791 | 0.6414 |
| **Baseline 2.3: BERT MiniLM + LR** | `C=0.5, balanced` | **0.4319** | **0.7613** | 0.3446 | 0.6233 | 0.4438 | 0.55 | 0.3626 | 0.5511 | 0.4374 | 0.7596 |
| **Baseline 3: Network-only (15D) + LR** | `C=5.0, balanced` | 0.1666 | 0.4944 | 0.1708 | 0.6200 | 0.2678 | 0.36 | 0.1685 | 0.9222 | 0.2850 | 0.2152 |
| **Fusion 0 (Ref): Raw Concat + LR** | `C=0.5, balanced` | 0.4290 | 0.7585 | 0.3452 | 0.6011 | 0.4386 | 0.55 | 0.3649 | 0.5389 | 0.4352 | 0.7628 |
| **Fusion 1: Block-L2 Early + LR** | `λ=0.25, C=0.5` | 0.4306 | 0.7594 | 0.3447 | 0.6078 | 0.4399 | 0.55 | 0.3660 | 0.5356 | 0.4348 | 0.7639 |
| **Fusion 2: Late Fusion ($\alpha=0.05$)** | `α=0.05` | 0.4306 | 0.7610 | **0.3454** | **0.6244** | **0.4448** | 0.55 | **0.3656** | **0.5500** | **0.4392** | 0.7618 |
| **Non-linear (LightGBM): BERT-only** | `d=6, l=31, it=497` | 0.4117 | 0.7512 | 0.4635 | 0.3244 | 0.3817 | 0.27 | 0.3481 | 0.5667 | 0.4313 | 0.7466 |
| **Non-linear (LightGBM): Network-only** | `d=4, l=15, it=17` | 0.1693 | 0.5004 | 0.1710 | 0.6000 | 0.2661 | 0.49 | 0.1714 | 0.6378 | 0.2702 | 0.4157 |
| **Non-linear (LightGBM): Combined** | `d=6, l=31, it=495` | 0.4091 | 0.7491 | 0.4617 | 0.2944 | 0.3596 | 0.31 | 0.3766 | 0.5122 | 0.4341 | 0.7735 |

---

## 3. Phân tích Chuyên sâu & Trả lời các Câu hỏi Nghiên cứu (RQ1 – RQ3)

### 3.1. Hiệu quả của Language Features (Trả lời RQ1 & Kiểm định H1)

* **BERT áp đảo toàn diện:** Trong nhóm văn bản, `BERT MiniLM + LR` đạt chất lượng xếp hạng cao nhất với `Test PR-AUC = 0.4319` (gấp **2.55 lần** mức sàn ngẫu nhiên `0.1696`) và `Test ROC-AUC = 0.7613`, vượt xa `TF-IDF` (`PR-AUC = 0.4089`, `ROC-AUC = 0.7128`) và `Word2Vec` (`PR-AUC = 0.2997`, `ROC-AUC = 0.6891`).
* **Lý giải nhất quán:** `TF-IDF` bắt tốt từ thóa mạ hiển ngôn (`'retarded'`, `'bitch'`, `'retard'`) nên giữ Precision ổn (`0.3609`), nhưng bỏ sót hơn một nửa số mẫu độc hại ẩn ý. `Word2Vec` cộng trung bình vector cả câu làm mất cấu trúc cú pháp nên báo động giả tăng cao (`1,362` FP tại `T=0.50`). `BERT` nắm bắt ngữ cảnh hai chiều nên vừa giữ được Recall cao (`0.6233`), vừa kiểm soát tốt sai số.
* **Kết luận H1:** **Được ủng hộ mạnh mẽ.** Tín hiệu ngôn ngữ là yếu tố dự báo chủ lực trong bài toán phát hiện tương tác độc hại trên CAD.

### 3.2. Giá trị dự đoán độc lập của 15 Network Features (Trả lời RQ2 & Kiểm định H2)

* **Năng lực phân tách độc lập ngang mức ngẫu nhiên:** Khi đánh giá bằng các độ đo không phụ thuộc ngưỡng, `Baseline 3: Network-only + LR` chỉ đạt `Test PR-AUC = 0.1666` (thấp hơn mức sàn Majority Class `0.1696`) và `Test ROC-AUC = 0.4944` (thấp hơn mốc tung đồng xu `0.5000`). Ngay cả khi chuyển sang mô hình cây phi tuyến `LightGBM`, kết quả vẫn đứng yên ở `Test PR-AUC = 0.1693` và `Test ROC-AUC = 0.5004`.
* **Phản biện lại "ảo giác điểm mù" từ Midterm 2:** Tại ngưỡng `0.50`, trong `339` mẫu độc hại thực tế bị BERT bỏ sót (`FN`), `Network-only` gắn nhãn độc hại cho `201` mẫu (`59.29%`). Tuy nhiên, trên toàn bộ `5,307` mẫu Test, `Network-only` gắn nhãn độc hại cho tới `3,267` mẫu (`61.56%` toàn tập). Do đó, hệ số nâng hiệu quả đạt:

  $$
  \text{Lift} = \frac{59.29\%}{61.56\%} = 0.963\times < 1.0
  $$

  Điều này chứng minh tỷ lệ phủ \~59.3% không đến từ khả năng "giải cứu" điểm mù của BERT, mà là hệ quả của việc mô hình quét lưới dương tính quá rộng (`2,709` báo động giả).
* **Nguyên nhân bản chất:** 15 đặc trưng đồ thị thuần túy chỉ đo hình học tương tác (bậc ra/vào, độ sâu, PageRank, quy mô) mà không mang ngữ nghĩa văn bản, nên không phân biệt được giữa một luồng tranh luận sôi nổi nhưng lịch sự với một luồng công kích độc hại trên các hội thoại mới hoàn toàn ở tập Test.
* **Kết luận H2:** **Không được ủng hộ ở mức độc lập toàn cục.** 15 đặc trưng cấu trúc mạng thuần túy không đủ năng lực tự phân loại hoặc xếp hạng tương tác độc hại.

### 3.3. Tác động của việc Kết hợp Ngôn ngữ + Mạng (Trả lời RQ3 & Kiểm định H3)

* **Không có cải thiện thực chất trên thước đo không phụ thuộc ngưỡng:** So với chuẩn đối chiếu `BERT-only` (`Test PR-AUC = 0.4319`, `ROC-AUC = 0.7613`), cả 4 phương án kết hợp đều cho `Test PR-AUC` thấp hơn nhẹ:
  * `Raw Concatenation`: `0.4290` (`-0.0029`)
  * `Block-L2 Early Fusion (λ=0.25)`: `0.4306` (`-0.0013`)
  * `Late Fusion (α=0.05)`: `0.4306` (`-0.0013`)
  * `LightGBM Combined`: `0.4091` (`-0.0026` so với `LightGBM BERT-only` `0.4117`)
* **Phân tích đường cong trộn xác suất Late Fusion ($\alpha$):** Khi quét $\alpha$ từ `0.00` (100% BERT) đến `1.00` (100% Network), `Test PR-AUC` giảm đơn điệu từ `0.4319` xuống `0.1666`. Tập Validation tự động chọn $\alpha^* = 0.05$ (giữ **95% trọng số BERT** và chỉ lấy **5% trọng số Network**), làm `F1@0.50` nhích siêu nhẹ `+0.0010` (`0.4448` vs `0.4438`) và `F1@T*` nhích `+0.0018` (`0.4392` vs `0.4374`) — mức chênh lệch rất nhỏ và cần kiểm định ý nghĩa thống kê ở Giai đoạn 3.
* **Giải mã hiện tượng lệch ngưỡng từ Midterm 2:** Khi áp dụng chung quy tắc dò ngưỡng trên Validation, cả `BERT-only` và các mô hình `Combined` đều hội tụ về cùng ngưỡng $T^* = 0.55$ (`Val F1` đạt `0.4867`–`0.4920`), và khi áp sang Test thì tất cả đều có `F1@0.55` thấp hơn `F1@0.50` do dịch chuyển phân bố nhẹ giữa 304 hội thoại Validation và 342 hội thoại Test. Điều này xác nhận nhận định của Giảng viên: chênh lệch ở Midterm 2 chịu ảnh hưởng trực tiếp từ sự bất đối xứng ngưỡng (`0.50` vs `0.54`).

---

## 4. Kiểm chéo Fairness Audit & Đóng gói Bàn giao sang Giai đoạn 3

Toàn bộ kết quả Giai đoạn 1 và Giai đoạn 2 đã vượt qua 3 bước kiểm định tự động (`Fairness Audit [PASS]`):

1. Toàn bộ 11 mô hình đều đánh giá trên đúng `5,307` mẫu Test cố định, `0` giá trị `NaN`/`Inf`.
2. Đồ thị tương tác được dựng tách biệt trên từng split (`DISJOINT_ZERO_OVERLAP`), không rò rỉ dữ liệu.
3. Mọi siêu tham số ($C$, $\lambda$, $\alpha$, `best_iteration`) và ngưỡng quyết định ($T^*$) đều được chọn duy nhất trên tập Validation.

Toàn bộ dữ liệu đầu ra đã được đóng gói thành một nguồn sự thật duy nhất (`SNA_Group08_GD1_GD2_Artifacts.zip`) gồm `master_results_summary.csv`, `master_test_predictions.csv`, `master_val_predictions.csv`, `late_fusion_alpha_curve.csv`, `feature_matrices.npz` và `fairness_audit_report.json` để 4 thành viên triển khai song song Giai đoạn 3 (Bootstrap 95% CI, McNemar's Test, Error Analysis 4 chiều, Ablation Study 5 nhóm đặc trưng mạng và Subgroup Analysis).