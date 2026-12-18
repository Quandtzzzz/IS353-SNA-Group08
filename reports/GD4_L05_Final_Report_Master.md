# BÁO CÁO FINAL TỔNG HỢP (BẢN THẢO CHUẨN HÓA – L05)

**TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN – ĐHQG-HCM**\
**Môn học:** Phân tích Mạng xã hội (`IS353.R11`) | **Nhóm thực hiện:** Nhóm 08\
**Đề tài B.9:** *Detecting Toxic Conversations Using Network and Language Signals*\
**Giảng viên hướng dẫn:** TS. Trần Hưng Nghiệp (`nghiepth@uit.edu.vn`)\
**Thành viên Nhóm 08:** Võ Hồ Trung Quân (23521273), Trần Đình Trung Hiếu (23520494), Lê Thanh Hùng (23520562), Đinh Văn Lâm (23520829)\
**Biên tập hợp nhất (`L05`):** Đinh Văn Lâm (`Lamdv1504`) | **Trạng thái:** Đã khóa 100% số liệu GĐ1, GĐ2, `HI03`, `L03`, `L04`; giữ mốc tích hợp minh bạch cho `HI04`, `H04`, `Q03`, `Q04`, `H05`.

---

## Bảng Chữ viết tắt

| Ký hiệu | Thuật ngữ đầy đủ | Ý nghĩa trong báo cáo |
| :--- | :--- | :--- |
| **CAD** | Contextual Abuse Dataset | Bộ dữ liệu lạm dụng theo ngữ cảnh từ Reddit (Vidgen et al., 2021) |
| **PR-AUC** | Precision–Recall Area Under Curve | Diện tích dưới đường cong Precision–Recall (`Average Precision`), thước đo cốt lõi cho dữ liệu mất cân bằng |
| **ROC-AUC** | Receiver Operating Characteristic AUC | Diện tích dưới đường cong ROC, đo năng lực xếp hạng giữa lớp Độc hại và Không độc hại |
| **LR** | Logistic Regression | Bộ phân loại hồi quy logistic (`class_weight='balanced'`, `random_state=42`) |
| **LGBM** | LightGBM | Mô hình Gradient Boosted Decision Trees dùng cho đối chứng phi tuyến |
| **BERT** | `all-MiniLM-L6-v2` | Mô hình nhúng câu theo ngữ cảnh 384 chiều (SentenceTransformers) |
| **CI** | Confidence Interval | Khoảng tin cậy Bootstrap 95% (`n_boot = 1,000`, `seed = 42`) |
| **$T^*$** | Validation-Tuned Threshold | Ngưỡng phân loại tối ưu hóa `Val F1-score` trên `[0.10, 0.90]` |
| **TP / FP / TN / FN** | True/False Positive/Negative | Bốn thành phần của Ma trận nhầm lẫn (Confusion Matrix) |
| **RQ / H** | Research Question / Hypothesis | Câu hỏi nghiên cứu (`RQ1`–`RQ4`) và Giả thuyết (`H1`–`H3`) |

---

## Danh mục Bảng & Hình

* **Bảng 1:** Thống kê 3 tập dữ liệu CAD sau kiểm toán và xác minh `0%` giao cắt `conversation_id`.
* **Bảng 2:** Đối chiếu phương pháp luận trước (Midterm 2) và sau chuẩn hóa (Final).
* **Bảng 3:** Hiệu năng công bằng của 13 mô hình trên tập Test cố định ($N = 5{,}307$).
* **Bảng 4:** Khoảng tin cậy Bootstrap 95% CI (`n_boot = 1,000`, `seed = 42`) cho toàn bộ 13 mô hình (`HI03`).
* **Bảng 5:** Kiểm định Paired Bootstrap Test ($\Delta\text{PR-AUC}$, $\Delta\text{F1}$) và McNemar's Test (`HI03`).
* **Bảng 6:** Ma trận chuyển đổi 4 chiều (`Transition Matrix`) giữa BERT-only và các mô hình Kết hợp (`L03`).
* **Bảng 7:** Hồ sơ 15 đặc trưng mạng và độ dịch chuyển xác suất theo 4 nhóm chuyển đổi (`L03`).
* **Bảng 8:** Trích dẫn 12 ví dụ hội thoại thực tế tiêu biểu trên tập Test (`L03`).
* **Bảng 9:** Tổng kết trả lời `RQ1`–`RQ4` và trạng thái kiểm định `H1`–`H3` (`L04`).
* **Hình 1:** Khoảng tin cậy Bootstrap 95% CI trên tập Test cho 13 mô hình (`hi03_bootstrap_95ci_all_models.png`).
* **Hình 2:** Hiệu số Paired Bootstrap $\Delta\text{PR-AUC}$ và $\Delta\text{F1@0.50}$ so với BERT-only (`hi03_paired_delta_ci_vs_bert.png`).
* **Hình 3:** Phân rã Error Analysis 4 chiều và đánh đổi lợi ích ròng $\Delta\text{TP}$ vs $\Delta\text{FP}$ (`l03_4way_transition_comparison.png`).
* **Hình 4:** Cơ chế thiên lệch cấu trúc mạng và vùng đảo nhãn của Block-L2 Early Fusion (`l03_quadrant_structural_bias.png`).

---

## Chương 1. Đặt vấn đề & Khung Nghiên cứu (Problem Formulation)

1. **Bối cảnh:** Phát hiện ngôn ngữ độc hại trong hội thoại mạng xã hội thường dựa vào nội dung văn bản đơn lẻ, dẫn tới bỏ sót các biểu đạt ẩn ý, châm biếm hoặc lách từ phụ thuộc vào cấu trúc tranh luận. Nghiên cứu đặt mục tiêu kiểm chứng một cách khoa học, có kiểm soát liệu đặc trưng mạng tương tác người dùng (`speaker–reply_to`) có mang lại giá trị dự đoán độc lập hoặc giá trị bổ sung thực chất cho đặc trưng ngôn ngữ trên bộ dữ liệu Contextual Abuse Dataset (CAD) hay không.
2. **Bốn Câu hỏi Nghiên cứu (`RQ1`–`RQ4`):**
   * **RQ1:** Language features có hiệu quả như thế nào trong việc phát hiện toxic interactions trên CAD?
   * **RQ2:** Network features xây dựng từ cấu trúc `speaker–reply_to` có predictive value độc lập trong việc phát hiện toxic interactions hay không?
   * **RQ3:** Việc bổ sung network features vào language features có cải thiện hiệu năng so với Text-only model hay không?
   * **RQ4:** Những network features nào đóng góp nhiều nhất cho khả năng phát hiện toxic interactions?
3. **Ba Giả thuyết Kiểm định (`H1`–`H3`):**
   * **H1:** Language features chứa thông tin hữu ích để phân biệt các lớp toxic interaction.
   * **H2:** Network features chứa thông tin dự đoán độc lập liên quan đến toxic interaction.
   * **H3:** Việc bổ sung network features vào language features cải thiện khả năng phát hiện toxic interactions so với chỉ dùng language features.

---

## Chương 2. Nghiên cứu Liên quan (Related Work)

Các nghiên cứu trước về phát hiện ngôn ngữ lạm dụng đã phát triển từ mô hình từ khóa/ngữ nghĩa câu đơn lẻ (Davidson et al., 2017 [4]) đến tích hợp ngữ cảnh hội thoại và thông tin mạng xã hội. Vidgen et al. (2021) [1, 2, 3] xây dựng bộ dữ liệu **CAD** từ Reddit, phân biệt rõ nhãn chính (`IdentityDirectedAbuse`, `PersonDirectedAbuse`, `AffiliationDirectedAbuse`) cùng ngữ cảnh câu trước đó. Về hướng khai thác cấu trúc tương tác, Chatzakou et al. (2017) [6] dùng các đặc trưng mạng người dùng/cộng đồng phát hiện bắt nạt trên Twitter; del Valle-Cano et al. (2023) [7] kết hợp BERT với đặc trưng hồ sơ người dùng (`SocialHaterBERT`); và Nouri et al. (2025) [5] khai thác đồ thị phản hồi hội thoại bằng GNN. Đề tài này thiết kế một thực nghiệm kiểm soát chặt chẽ trên CAD để tách bạch đóng góp thực sự của **tín hiệu ngôn ngữ** và **15 đặc trưng mạng tĩnh** dưới cùng chuẩn đánh giá công bằng.

---

## Chương 3. Kiểm toán Dữ liệu & Chống Rò rỉ Đồ thị (Data & Graph Leakage Audit)

### 3.1. Xử lý 885 mẫu lệch phân chia & Chuẩn hóa Định danh
Từ `26,550` dòng nguyên bản trong `data/cad.csv`, sau bước lọc các dòng khuyết nhãn chính hoặc nội dung `[deleted]`/`[removed]` còn `24,299` dòng. Kiểm toán cột `meta.split` làm rõ chính xác `885` dòng chênh lệch so với tổng 3 tập (`23,414`) là các nhãn loại trừ sẵn của tác giả CAD: `exclude_bot = 568`, `exclude_lang = 316`, `exclude_image = 1` (`798` Không độc hại, `87` Độc hại). Toàn bộ `885` mẫu này được loại bỏ **trước khi dựng đồ thị**, đồng thời chốt khóa hợp nhất duy nhất `utt_id` (`0` trùng lặp, thay cho `msg_id` có `295` dòng trùng title/body) và quy đổi tài khoản ẩn danh thành định danh riêng `deleted_<utt_id>`.

### 3.2. Bảng 1: Thống kê 3 tập dữ liệu sạch & Xác minh 0% Graph Leakage

| Tập dữ liệu | Số bình luận | Số hội thoại (`conversation_id`) | Không độc hại (0) | Độc hại (1) | Tỷ lệ độc hại |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 13,582 | 743 | 11,183 | 2,399 | 17.66% |
| **Validation (Dev)** | 4,525 | 304 | 3,730 | 795 | 17.57% |
| **Test** | 5,307 | 342 | 4,407 | 900 | 16.96% |
| **Tổng cộng** | **23,414** | **1,389** | **19,320** | **4,094** | **17.49%** |

* Kiểm tra giao cắt `conversation_id`: `Train ∩ Val = 0`, `Train ∩ Test = 0`, `Val ∩ Test = 0` (`DISJOINT_ZERO_OVERLAP`). Pipeline vẫn dựng đồ thị `NetworkX` độc lập trên từng split và chỉ `fit` `TfidfVectorizer` / `StandardScaler` / `Normalizer` trên `Train`. *(Phần mở rộng diễn giải từ Quân `Q05`: [Chờ ghép từ Q05].)*

---

## Chương 4. Nguyên lý Thực nghiệm Công bằng & Phương pháp Kết hợp

### 4.1. Bảng 2: Khắc phục toàn diện góp ý từ Midterm 2

| Tiêu chí | Thực nghiệm Midterm 2 | Chuẩn hóa Giai đoạn 1–4 (Final) |
| :--- | :--- | :--- |
| **885 mẫu lệch split** | Nằm lẫn trước khi tách split | Giải trình rõ (`bot`/`lang`/`image`) và lọc trước khi dựng đồ thị |
| **Không gian dò `C`** | Mỗi mô hình 1 lưới khác nhau | Khóa 1 lưới `C ∈ {0.01, 0.1, 0.5, 1.0, 5.0}`, `balanced`, chọn theo `Val PR-AUC` |
| **Ngưỡng quyết định** | Baseline `0.50` vs Combined `0.54` | Báo cáo song song cả `T = 0.50` và `T*` (dò trên Val) cho **mọi** mô hình |
| **Độ đo đánh giá** | Chỉ có độ đo phụ thuộc ngưỡng | Bổ sung `PR-AUC` (`AP`) và `ROC-AUC` không phụ thuộc ngưỡng |
| **Tính tái lập** | Còn `list(set)` và Markdown mâu thuẫn | Cố định `RANDOM_STATE = 42`, sửa `sorted()`, kiểm toán `0` NaN |

### 4.2. Kiến trúc Baselines & 3 Cơ chế Kết hợp có Nguyên tắc
* **5 Baselines:** `B1` Majority Class; `B2.1` TF-IDF (10,000 unigram/bigram) + LR; `B2.2` Word2Vec (GloVe 300D) + LR; `B2.3` BERT (`all-MiniLM-L6-v2` 384D) + LR; `B3` Network-only (15 đặc trưng chia 5 nhóm: Bậc tương tác, PageRank, Tương tác cặp đôi, Cây phản hồi, Quy mô hội thoại) + LR.
* **Principled Fusion & Đối chứng:**
  1. *Fusion 0 (Raw Concatenation):* Ghép thẳng `384D + 15D = 399D` + LR.
  2. *Fusion 1 (Block-L2 Early Fusion):* Chuẩn hóa L2 riêng từng khối để cân bằng độ lớn, ghép `[\hat{x}_BERT, λ · \hat{x}_Net]` với `λ ∈ {0.1, 0.25, 0.5, 1.0}` chọn trên Validation (`λ* = 0.25`).
  3. *Fusion 2 (Late Fusion):* Trộn xác suất `p_comb = (1 - α) · p_BERT + α · p_Net` với `α ∈ [0.00, 1.00]` chọn trên Validation (`α* = 0.05`).
  4. *Đối chứng phi tuyến (`LightGBM`):* Chạy trên cả 3 nhánh (`BERT`, `Network`, `Combined`) với `early_stopping=40` trên Validation.
  5. *Mở rộng `Text-on-Graph` (`Ext B1`, `Ext B2`):* Ghép embedding câu cha theo cạnh `reply_to` (`BERT_child + λ_p · BERT_parent + cos_sim`, khớp `90.43%` trên Test) có hoặc không kèm 15 đặc trưng mạng.

---

## Chương 5. Kết quả Thực nghiệm Công bằng & Kiểm định Độ tin cậy Thống kê

### 5.1. Bảng 3: Kết quả Công bằng 13 Mô hình trên Tập Test ($N = 5{,}307$)

| Mô hình | Cấu hình Val | Test PR-AUC | Test ROC-AUC | P@0.50 | R@0.50 | F1@0.50 | Val $T^*$ | P@$T^*$ | R@$T^*$ | F1@$T^*$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1: Majority Class** | `most_frequent` | 0.1696 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.50 | 0.0000 | 0.0000 | 0.0000 |
| **B2.1: TF-IDF + LR** | `C=1.0` | 0.4089 | 0.7128 | 0.3609 | 0.4711 | 0.4087 | 0.49 | 0.3552 | 0.4878 | 0.4110 |
| **B2.2: Word2Vec + LR** | `C=0.1` | 0.2997 | 0.6891 | 0.2782 | 0.5833 | 0.3767 | 0.48 | 0.2684 | 0.6456 | 0.3791 |
| **B2.3: BERT + LR (Ref)** | `C=0.5` | **0.4319** | **0.7613** | 0.3446 | 0.6233 | 0.4438 | 0.55 | 0.3626 | 0.5511 | 0.4374 |
| **B3: Network-only + LR** | `C=5.0` | 0.1666 | 0.4944 | 0.1708 | 0.6200 | 0.2678 | 0.36 | 0.1685 | 0.9222 | 0.2850 |
| **F0: Raw Concat + LR** | `C=0.5` | 0.4290 | 0.7585 | 0.3452 | 0.6011 | 0.4386 | 0.55 | 0.3649 | 0.5389 | 0.4352 |
| **F1: Block-L2 Early + LR** | `λ=0.25, C=0.5` | 0.4306 | 0.7594 | 0.3447 | 0.6078 | 0.4399 | 0.55 | 0.3660 | 0.5356 | 0.4348 |
| **F2: Late Fusion** | `α=0.05` | 0.4306 | 0.7610 | 0.3454 | **0.6244** | **0.4448** | 0.55 | 0.3656 | 0.5500 | 0.4392 |
| **LGBM: BERT-only** | `d=6, l=31, it=497` | 0.4117 | 0.7512 | **0.4635** | 0.3244 | 0.3817 | 0.27 | 0.3481 | 0.5667 | 0.4313 |
| **LGBM: Network-only** | `d=4, l=15, it=17` | 0.1693 | 0.5004 | 0.1710 | 0.6000 | 0.2661 | 0.49 | 0.1714 | 0.6378 | 0.2702 |
| **LGBM: Combined** | `d=6, l=31, it=495` | 0.4091 | 0.7491 | 0.4617 | 0.2944 | 0.3596 | 0.31 | **0.3766** | 0.5122 | 0.4341 |
| **Ext B1: BERT+Parent** | `λ_p=0.1, C=0.5` | 0.4341 | 0.7611 | 0.3462 | 0.6100 | 0.4417 | 0.53 | 0.3615 | 0.5700 | **0.4424** |
| **Ext B2: Full Context** | `λ_p=0.1, λ_net=0.25, C=1.0` | **0.4357** | 0.7593 | 0.3433 | 0.5989 | 0.4364 | 0.57 | 0.3704 | 0.5033 | 0.4268 |

### 5.2. Bảng 4 & Bảng 5: Khoảng tin cậy Bootstrap 95% CI & Kiểm định Cặp (`HI03`)

* **Bootstrap 95% CI (`n_boot = 1,000`, `seed = 42`):**
  * `BERT + LR` (`PR-AUC = 0.4319 [0.4014, 0.4643]`, `ROC-AUC = 0.7613 [0.7437, 0.7774]`, `F1@0.50 = 0.4438 [0.4197, 0.4660]`).
  * `Network-only + LR` (`PR-AUC = 0.1666 [0.1547, 0.1822]`, `ROC-AUC = 0.4944 [0.4737, 0.5147]`) và `LGBM Network` (`PR-AUC = 0.1693 [0.1567, 0.1830]`, `ROC-AUC = 0.5004 [0.4802, 0.5200]`) chứa trọn mốc ngẫu nhiên (`0.1696` và `0.5000`).
  * Mọi phương án `Fusion` tuyến tính (`F0`: `[0.3989, 0.4619]`; `F1`: `[0.4005, 0.4630]`; `F2`: `[0.4001, 0.4638]`) đều chồng lấn sâu với `BERT-only`.

![Hình 1: Khoảng tin cậy Bootstrap 95% CI trên tập Test cho 13 mô hình](../figures/hi03_bootstrap_95ci_all_models.png)

* **Paired Bootstrap & McNemar's Test (`α = 0.05`):**

| Cặp so sánh | $\Delta$PR-AUC [95% CI] | $p_{\text{PR}}$ | $\Delta$F1@0.50 [95% CI] | $p_{\text{F1@0.5}}$ | $\Delta$F1@$T^*$ ($p$) | McNemar $p$ (`0.50` / $T^*$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **F0: Raw Concat** vs BERT | -0.0029 [-0.0078, +0.0019] | 0.2757 | -0.0052 [-0.0127, +0.0024] | 0.1878 | -0.0022 (0.6274) | 0.1079 / 0.1557 |
| **F1: Block-L2** vs BERT | -0.0013 [-0.0057, +0.0036] | 0.6194 | -0.0039 [-0.0129, +0.0045] | 0.3716 | -0.0026 (0.5435) | 0.3382 / 0.0639 |
| **F2: Late Fusion** vs BERT | -0.0014 [-0.0028, +0.0003] | 0.1119 | +0.0010 [-0.0004, +0.0026] | 0.2418 | +0.0018 (0.0579) | 0.5078 / **0.0018*** |
| **LGBM Comb** vs LGBM BERT | -0.0026 [-0.0150, +0.0102] | 0.7193 | **-0.0221 [-0.0423, -0.0012]** | **0.0360** | +0.0028 (0.7512) | 0.9524 / <0.0001 |
| **Ext B1** vs BERT | +0.0022 [-0.0022, +0.0064] | 0.3676 | -0.0022 [-0.0086, +0.0048] | 0.5455 | +0.0050 (0.3417) | 0.1357 / 0.1958 |
| **Ext B2** vs Ext B1 | +0.0016 [-0.0026, +0.0059] | 0.4915 | -0.0052 [-0.0135, +0.0028] | 0.2038 | **-0.0157 (0.0040)** | 0.8026 / <0.0001 |
| **TF-IDF** vs BERT | -0.0230 [-0.0545, +0.0068] | 0.1299 | **-0.0352 [-0.0609, -0.0104]** | **0.0040** | **-0.0263 (0.0460)** | <0.0001 / 0.6373 |
| **Word2Vec** vs BERT | **-0.1323 [-0.1618, -0.0997]** | **0.0020** | **-0.0671 [-0.0892, -0.0438]** | **0.0020** | **-0.0583 (0.0020)** | <0.0001 / <0.0001 |
| **Network-only** vs BERT | **-0.2653 [-0.2960, -0.2336]** | **0.0020** | **-0.1760 [-0.1983, -0.1529]** | **0.0020** | **-0.1524 (0.0020)** | <0.0001 / <0.0001 |

*\*Ghi chú:* McNemar ở `F2` tại $T^*=0.55$ cho $p_{\text{exact}}=0.0018$ do 13 ca `FP→TN` (lớp đa số) vs 1 ca `TP→FN`, phản ánh Accuracy chứ không phải cải thiện phát hiện độc hại. *(Phần mở rộng độ nhạy ngưỡng `T ∈ [0.30, 0.70]` & lưới `C`: [Chờ ghép từ `HI04` / `HI05`].)*

![Hình 2: Hiệu số Paired Bootstrap Delta 95% CI so với BERT-only](../figures/hi03_paired_delta_ci_vs_bert.png)

---

## Chương 6. Phân tích Chuyên sâu: Error Analysis (`L03`), Ablation & Subgroup

### 6.1. Error Analysis 4 chiều & Hiệu số Lợi ích Ròng (`L03`)

| Cặp so sánh | Ngưỡng | `FN→TP` | `TP→FN` | $\Delta\text{TP}$ | `FP→TN` | `TN→FP` | $\Delta\text{FP}$ | Tổng đảo | $\Delta\text{F1}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F2: Late Fusion** vs BERT | $T=0.50$ | 1 | 0 | **+1** | 5 | 3 | **-2** | 9 (0.17%) | +0.0010 |
| **F2: Late Fusion** vs BERT | $T^*=0.55$ | 0 | 1 | -1 | 13 | 0 | **-13** | 14 (0.26%) | +0.0018 |
| **F1: Block-L2 Early** vs BERT | $T=0.50$ | 14 | 28 | -14 | 71 | 44 | **-27** | 157 (2.96%) | -0.0039 |
| **F0: Raw Concat** vs BERT | $T=0.50$ | 5 | 25 | -20 | 83 | 42 | **-41** | 155 (2.92%) | -0.0052 |
| **LGBM Comb** vs LGBM BERT | $T=0.50$ | 34 | 61 | -27 | 107 | 78 | **-29** | 280 (5.28%) | -0.0221 |
| **Ext B1: BERT+Parent** vs BERT | $T^*=0.53$ | 33 | 16 | **+17** | 35 | 69 | +34 | 153 (2.88%) | +0.0050 |
| **Ext B2: Full** vs BERT | $T^*=0.57$ | 8 | 51 | -43 | 125 | 23 | -102 | 207 (3.90%) | -0.0106 |

![Hình 3: Phân rã Error Analysis 4 chiều và đánh đổi lợi ích ròng Delta TP vs Delta FP](../figures/l03_4way_transition_comparison.png)

### 6.2. Cơ chế Thiên lệch Cấu trúc & 12 Ví dụ Hội thoại Thực tế (`L03`)
* **Giải mã cơ chế (`Block-L2 @ T=0.50`):** Nhánh mạng thực hiện *Root/Small-Thread Downweight* ($\Delta p \approx -0.075$ trên `FP→TN` với `50.7%` root và `TP→FN` với `35.7%` root) và *Deep/Crowded-Thread Upweight* ($\Delta p \approx +0.030$ trên `FN→TP` và `TN→FP`, đều `0.0%` root, `depth` TB `2.48–2.64`, `nU = 58–73`).
* **Minh họa 4 chiều (`12` mẫu từ `l03_curated_12_examples_early_l2.csv`):**
  * `FN→TP` (`14` ca): `cad_24555` (`conv=1123`, `depth=4`, công kích biến thể từ), `cad_22708` (`conv=618`, mỉa mai cá nhân — cũng là ca sửa duy nhất của `Late Fusion @ 0.50`), `cad_22784` (`conv=665`, lách chính tả `"*super reatard"`).
  * `TP→FN` (`28` ca): `cad_20644` (`conv=815`, `root=1`, chửi thề nặng nhưng thread nhỏ `nU=4` bị kéo tụt `0.6060→0.4884`), `cad_27432` (`conv=1082`, `root=1`), `cad_20605` (`conv=195`, `root=1`).
  * `FP→TN` (`71` ca): `cad_26558` (`conv=564`, tiêu đề *"Alex Jones on Trial \| What's Wrong with Zionism?"*), `cad_26910` (`conv=968`), `cad_260` (`conv=364`).
  * `TN→FP` (`44` ca): `cad_10736` (`conv=735`, tranh luận định nghĩa khủng bố `depth=4`), `cad_16059` (`conv=1071`, `nU=83`), `cad_7324` (`conv=529`, meme vô hại trong thread đông).

![Hình 4: Cơ chế thiên lệch cấu trúc mạng và vùng đảo nhãn Block-L2 Early Fusion](../figures/l03_quadrant_structural_bias.png)

### 6.3. Các mục Phân tích Sâu & Tích hợp Hệ thống Đang chờ Ghép
* **Phản biện Điểm mù (`RQ2`):** Đã chứng minh `Lift = 0.963x < 1.0` (`59.29%` vs `61.56%`). *(Subgroup Analysis theo 3 nhãn CAD & `reply_tree_depth`: [Chờ ghép từ `Q03`].)*
* **Ablation Study 5 nhóm đặc trưng mạng (`RQ4`):** `[Chờ ghép bảng Leave-One-Network-Group-Out ΔPR-AUC & ΔF1 từ Hùng H04].`
* **Demo Tương tác & Notebook Final:** Danh sách 8 `conversation_id` bàn giao đã khóa tại `artifacts_gd3_l03/l03_demo_conversations_handoff.csv` (`3`, `4`, `1123`, `618`, `815`, `564`, `735`, `1071`). `[Chờ ghép Notebook Final hợp nhất Q04 và app Demo H05].`

---

## Chương 7. Thảo luận Trả lời RQ1–RQ4, Chốt H1–H3, Hạn chế & Hướng phát triển (`L04`)

### 7.1. Bảng 9: Tổng kết Trả lời Nghiên cứu & Giả thuyết

| Mã | Câu hỏi / Giả thuyết | Kết luận chính thức |
| :--- | :--- | :--- |
| **RQ1 / H1** | Language features | **H1 được ủng hộ mạnh mẽ:** `BERT MiniLM + LR` đạt `PR-AUC = 0.4319` ($2.55\times$ Majority), `ROC-AUC = 0.7613`, vượt có ý nghĩa `Word2Vec` ($p=0.0020$), `Network-only` ($p=0.0020$), `TF-IDF` (`ROC-AUC`/`F1`, $p \le 0.0460$) và `LGBM BERT` (`PR-AUC`, $p=0.0320$). |
| **RQ2 / H2** | Network-only | **H2 bị bác bỏ ở mức toàn cục:** `PR-AUC = 0.1666 [0.1547, 0.1822]`, `ROC-AUC = 0.4944 [0.4737, 0.5147]` chứa trọn mức ngẫu nhiên (`LGBM` tương tự); độ phủ `59.29%` chỉ đạt `Lift = 0.963x`. |
| **RQ3 / H3** | Combined Fusion | **H3 chưa đủ bằng chứng bác bỏ $H_0$:** Không có phương án kết hợp nào vượt `BERT-only` có ý nghĩa thống kê (`p >= 0.05` trên `PR-AUC`/`ROC-AUC`/`F1`; `LGBM Comb` giảm `F1@0.50`, $p=0.0360$). `L03` chỉ rõ đánh đổi *Root Downweight vs Deep-Thread Upweight*. |
| **RQ4** | Đóng góp nhóm mạng | Trọng số và hồ sơ `L03` cho thấy `Reply Tree`, `Conv Scale` và `PageRank` tạo thiên lệch biên mạnh nhất; `out_degree_unw` / `pair_reply_count` mang dấu dương cao nhất. *(Xếp hạng chính thức chờ ghép Ablation `H04`.)* |

### 7.2. Hạn chế & Hướng Phát triển Tương lai
* **Hạn chế:** (1) Đồ thị cục bộ theo từng hội thoại để chống rò rỉ dữ liệu nên thiếu lịch sử hành vi dài hạn; (2) 15 đặc trưng đếm cấu trúc vô cảm với thái độ cạnh trả lời; (3) Dùng BERT đóng băng và bộ phân loại phẳng thay vì GNN end-to-end; (4) Dịch chuyển phân bố nhẹ giữa Validation (`T*=0.55`) và Test (`0.50`); (5) Nhãn nhị phân gộp 3 lớp lạm dụng và phụ thuộc ngữ cảnh ngoài chuỗi ở một số mẫu.
* **Hướng phát triển:** (1) Huấn luyện **GAT/GraphSAGE** trên `Text-on-Graph` (`BERT + Parent Context` có tín hiệu dương `PR-AUC = 0.4341`); (2) Mô hình hóa thái độ cạnh `reply_to` (stance/time-lag) để tách tranh luận lý lẽ khỏi công kích; (3) Hiệu chỉnh prior theo subreddit; (4) Phân loại đa nhiệm theo từng loại lạm dụng CAD.

---

## Tài liệu Tham khảo

1. B. Vidgen, D. Nguyen, H. Margetts, P. Rossini, and R. Tromble, "Introducing CAD: the Contextual Abuse Dataset," *Proceedings of NAACL-HLT*, pp. 2289–2303, 2021, doi: 10.18653/v1/2021.naacl-main.182.
2. B. Vidgen, D. Nguyen, H. Margetts, P. Rossini, and R. Tromble, "CAD: the Contextual Abuse Dataset," Zenodo, 2021, doi: 10.5281/zenodo.4881007.
3. ConvoKit, "Contextual Abuse Dataset (CAD) Corpus," Cornell University, ConvoKit Documentation.
4. T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language," *Proceedings of ICWSM*, vol. 11, no. 1, 2017.
5. C. Nouri, J.-P. Cointet, and C. Clavel, "Graphically Speaking: Unmasking Abuse in Social Media with Conversation Insights," *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics*, pp. 18271–18286, 2025, doi: 10.18653/v1/2025.acl-long.894.
6. D. Chatzakou, N. Kourtellis, J. Blackburn, E. De Cristofaro, G. Stringhini, and A. Vakali, "Mean Birds: Detecting Aggression and Bullying on Twitter," *Proceedings of the 2017 ACM on Web Science Conference*, pp. 13–22, 2017, doi: 10.1145/3091478.3091487.
7. G. del Valle-Cano, L. Quijano-Sánchez, F. Liberatore, and J. Gómez, "SocialHaterBERT: A dichotomous approach for automatically detecting hate speech on Twitter through textual analysis and user profiles," *Expert Systems with Applications*, vol. 216, 2023, Art. 119446, doi: 10.1016/j.eswa.2022.119446.
