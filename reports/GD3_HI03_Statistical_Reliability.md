# BÁO CÁO GIAI ĐOẠN 3 – CÔNG VIỆC HI03: KIỂM ĐỊNH ĐỘ TIN CẬY THỐNG KÊ

**Đề tài:** B.9. Detecting Toxic Conversations Using Network and Language Signals\
**Môn học:** Mạng xã hội – IS353.R11 (Nhóm 08)\
**Phụ trách:** Hiếu (`HI03`)\
**Mục tiêu công việc:** Trả lời trực diện yêu cầu số 1 của Giảng viên hướng dẫn (TS. Trần Hưng Nghiệp) — chứng minh bằng hệ thống kiểm định thống kê chuẩn hóa (`Bootstrap 95% CI`, `McNemar's Test` và `Paired Bootstrap Test`) rằng kết quả thực nghiệm GĐ1–GĐ2 là đáng tin cậy, không phải ngẫu nhiên, đồng thời cung cấp căn cứ định lượng (`p-value`) để chốt giả thuyết **H1, H2, H3**.

---

## 1. Thiết lập Kiểm định & Kiểm chứng Tính tái lập

Toàn bộ kiểm định được thực thi trực tiếp trên nguồn dự đoán đã kiểm toán ở GĐ2 (`artifacts_gd1_gd2/master_test_predictions.csv`, $N = 5{,}307$ mẫu Test gồm $4{,}407$ Không độc hại và $900$ Độc hại — tỷ lệ $16.96\%$) thông qua script tái lập [`scripts/hi03_statistical_reliability.py`](../scripts/hi03_statistical_reliability.py) và notebook [`notebooks/04_HI03_Statistical_Reliability.ipynb`](../notebooks/04_HI03_Statistical_Reliability.ipynb):

1. **Bootstrap 95% Confidence Interval (`bootstrap_ci`):** Lấy mẫu có hoàn lại `n_boot = 1,000` lần trên tập Test với `seed = 42` cố định (dùng chung một chuỗi chỉ số tái lấy mẫu cho mọi mô hình) để ước lượng khoảng tin cậy phân vị 95% (`[2.5%, 97.5%]`) cho 4 độ đo: **PR-AUC**, **ROC-AUC**, **F1@0.50** và **F1@Val $T^*$** trên toàn bộ **13 mô hình**.
2. **McNemar's Test (bảng tiếp liên $2 \times 2$):** So sánh trực tiếp dự đoán nhị phân đúng/sai từng mẫu giữa mô hình đối chiếu và mô hình ứng viên ở cả 2 chế độ ngưỡng (`T = 0.50` và `Val T*`). Tính song song **Exact Binomial two-sided $p$-value** (ưu tiên khi số mẫu bất đồng $b + c < 25$ và luôn chính xác ở mọi kích thước) và **$\chi^2$ hiệu chỉnh liên tục Edwards** (`correction=True`). Đã kiểm chéo độc lập với `scipy.stats.binomtest` và `scipy.stats.chi2.sf` (sai số tối đa $\le 5 \times 10^{-7}$ do làm tròn 6 chữ số thập phân).
3. **Paired Bootstrap Test (`n_boot = 1,000`, `seed = 42`):** Tính hiệu số cặp $\Delta = M_{\text{ứng viên}} - M_{\text{đối chiếu}}$ trên từng lần lấy mẫu bootstrap cho **$\Delta\text{PR-AUC}$**, **$\Delta\text{ROC-AUC}$**, **$\Delta\text{F1@0.50}$** và **$\Delta\text{F1@Val } T^*$**, trích xuất 95% CI của $\Delta$ và $p$-value hai phía (mức ý nghĩa $\alpha = 0.05$).
4. **Kiểm chéo toàn vẹn:** 100% ước lượng điểm của cả 13 mô hình khớp chính xác `0.0000` sai số với `artifacts_gd1_gd2/master_results_summary.csv`.

---

## 2. Kết quả Bootstrap 95% CI cho Toàn bộ 13 Mô hình (Tập Test: 5,307 mẫu)

Nguồn dữ liệu chi tiết: [`artifacts_gd3_hi03/hi03_bootstrap_95ci_summary.csv`](../artifacts_gd3_hi03/hi03_bootstrap_95ci_summary.csv)

| Mô hình | Val $T^*$ | Test PR-AUC [95% CI] | Test ROC-AUC [95% CI] | Test F1@0.50 [95% CI] | Test F1@$T^*$ [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B1: Majority Class** | 0.50 | 0.1696 [0.1598, 0.1796] | 0.5000 [0.5000, 0.5000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| **B2.1: TF-IDF + LR** | 0.49 | 0.4089 [0.3776, 0.4402] | 0.7128 [0.6924, 0.7319] | 0.4087 [0.3822, 0.4330] | 0.4110 [0.3843, 0.4345] |
| **B2.2: Word2Vec + LR** | 0.48 | 0.2997 [0.2766, 0.3267] | 0.6891 [0.6700, 0.7072] | 0.3767 [0.3540, 0.3983] | 0.3791 [0.3577, 0.4006] |
| **B2.3: BERT MiniLM + LR (Ref)** | 0.55 | **0.4319 [0.4014, 0.4643]** | **0.7613 [0.7437, 0.7774]** | 0.4438 [0.4197, 0.4660] | 0.4374 [0.4111, 0.4619] |
| **B3: Network-only (15D) + LR** | 0.36 | 0.1666 [0.1547, 0.1822] | 0.4944 [0.4737, 0.5147] | 0.2678 [0.2507, 0.2847] | 0.2850 [0.2696, 0.2991] |
| **F0: Raw Concat (BERT+Net) + LR** | 0.55 | 0.4290 [0.3989, 0.4619] | 0.7585 [0.7407, 0.7745] | 0.4386 [0.4148, 0.4608] | 0.4352 [0.4097, 0.4605] |
| **F1: Block-L2 Early ($\lambda=0.25$) + LR** | 0.55 | 0.4306 [0.4005, 0.4630] | 0.7594 [0.7412, 0.7757] | 0.4399 [0.4159, 0.4622] | 0.4348 [0.4097, 0.4592] |
| **F2: Late Fusion ($\alpha=0.05$)** | 0.55 | 0.4306 [0.4001, 0.4638] | 0.7610 [0.7432, 0.7773] | **0.4448 [0.4207, 0.4666]** | **0.4392 [0.4130, 0.4636]** |
| **LGBM: BERT-only (384D)** | 0.27 | 0.4117 [0.3792, 0.4462] | 0.7512 [0.7325, 0.7674] | 0.3817 [0.3519, 0.4122] | 0.4313 [0.4048, 0.4535] |
| **LGBM: Network-only (15D)** | 0.49 | 0.1693 [0.1567, 0.1830] | 0.5004 [0.4802, 0.5200] | 0.2661 [0.2493, 0.2831] | 0.2702 [0.2528, 0.2863] |
| **LGBM: Combined (BERT+Net)** | 0.31 | 0.4091 [0.3792, 0.4426] | 0.7491 [0.7315, 0.7651] | 0.3596 [0.3301, 0.3899] | 0.4341 [0.4079, 0.4588] |
| **Ext B1: BERT + Parent Context + LR** | 0.53 | 0.4341 [0.4029, 0.4653] | 0.7611 [0.7433, 0.7771] | 0.4417 [0.4179, 0.4640] | 0.4424 [0.4178, 0.4657] |
| **Ext B2: BERT + Parent + 15 Net + LR** | 0.57 | **0.4357 [0.4056, 0.4674]** | 0.7593 [0.7412, 0.7755] | 0.4364 [0.4134, 0.4589] | 0.4268 [0.4011, 0.4519] |

![Biểu đồ khoảng tin cậy Bootstrap 95% CI cho toàn bộ 13 mô hình](../figures/hi03_bootstrap_95ci_all_models.png)

### Nhận xét từ Bảng 95% CI:
* **Độ ổn định ước lượng tốt:** Trên $N = 5{,}307$ mẫu Test, bề rộng khoảng tin cậy 95% của nhóm mô hình ngôn ngữ/kết hợp khá chặt (khoảng $\pm 0.031$ với PR-AUC, $\pm 0.017$ với ROC-AUC và $\pm 0.023$ với F1-score).
* **Khẳng định chắc chắn sự thất bại độc lập của Network-only (RQ2 / H2):** Cả `B3: Network-only + LR` (`PR-AUC 95% CI = [0.1547, 0.1822]`, `ROC-AUC 95% CI = [0.4737, 0.5147]`) lẫn `LGBM: Network-only` (`PR-AUC 95% CI = [0.1567, 0.1830]`, `ROC-AUC 95% CI = [0.4802, 0.5200]`) đều **chứa trọn mốc ngẫu nhiên** (`PR-AUC = 0.1696` và `ROC-AUC = 0.5000`) trong khoảng tin cậy 95%. Điều này bác bỏ hoàn toàn khả năng 15 đặc trưng đồ thị thuần túy tự phân loại độc hại trên các hội thoại mới.
* **Chồng lấn gần như hoàn toàn giữa BERT-only và toàn bộ nhóm Fusion / Text-on-Graph:** Dải 95% CI của `BERT-only` (`[0.4014, 0.4643]`) chồng lấn sâu với `Raw Concat`, `Block-L2`, `Late Fusion`, `Ext B1` và `Ext B2`, do đó bắt buộc phải kiểm định cặp (Paired Bootstrap & McNemar) để tách phương sai mẫu dùng chung.

---

## 3. Kết quả Paired Bootstrap Test (So sánh Cặp 1,000 lần, $\alpha = 0.05$)

Nguồn dữ liệu chi tiết: [`artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv`](../artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv)

| Nhóm kiểm định | Cặp so sánh (Ứng viên vs Đối chiếu) | $\Delta$PR-AUC [95% CI] | $p_{\text{PR-AUC}}$ | $\Delta$F1@0.50 [95% CI] | $p_{\text{F1@0.50}}$ | $\Delta$F1@$T^*$ | $p_{\text{F1@}T^*}$ | Kết luận ($\alpha = 0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **H3 (Linear)** | **F0: Raw Concat** vs BERT | -0.0029 [-0.0078, +0.0019] | 0.2757 | -0.0052 [-0.0127, +0.0024] | 0.1878 | -0.0022 | 0.6274 | Không ý nghĩa (n.s.) |
| **H3 (Linear)** | **F1: Block-L2 Early** vs BERT | -0.0013 [-0.0057, +0.0036] | 0.6194 | -0.0039 [-0.0129, +0.0045] | 0.3716 | -0.0026 | 0.5435 | Không ý nghĩa (n.s.) |
| **H3 (Linear)** | **F2: Late Fusion ($\alpha=0.05$)** vs BERT | -0.0014 [-0.0028, +0.0003] | 0.1119 | +0.0010 [-0.0004, +0.0026] | 0.2418 | +0.0018 | 0.0579 | Không ý nghĩa (n.s.) |
| **H3 (Phi tuyến)** | **LGBM Combined** vs LGBM BERT | -0.0026 [-0.0150, +0.0102] | 0.7193 | **-0.0221 [-0.0423, -0.0012]** | **0.0360** | +0.0028 | 0.7512 | Giảm F1@0.50 có ý nghĩa; PR-AUC & F1@$T^*$ n.s. |
| **Ext (Hướng B)** | **Ext B1 (BERT+Parent)** vs BERT | +0.0022 [-0.0022, +0.0064] | 0.3676 | -0.0022 [-0.0086, +0.0048] | 0.5455 | +0.0050 | 0.3417 | Xu hướng dương PR-AUC nhưng n.s. |
| **Ext (Hướng B)** | **Ext B2 (Full)** vs BERT | +0.0037 [-0.0030, +0.0096] | 0.2577 | -0.0074 [-0.0165, +0.0021] | 0.1199 | -0.0106 | 0.0799 | Xu hướng dương PR-AUC nhưng n.s. |
| **Ext (Biên 15 Net)** | **Ext B2** vs Ext B1 | +0.0016 [-0.0026, +0.0059] | 0.4915 | -0.0052 [-0.0135, +0.0028] | 0.2038 | **-0.0157** | **0.0040** | Thêm 15 Net làm giảm F1@$T^*$ có ý nghĩa |
| **H1 (Baselines)** | **TF-IDF** vs BERT | -0.0230 [-0.0545, +0.0068] | 0.1299 | **-0.0352 [-0.0609, -0.0104]** | **0.0040** | **-0.0263** | **0.0460** | BERT hơn có ý nghĩa trên ROC-AUC ($p=0.002$), F1 |
| **H1 (Baselines)** | **Word2Vec** vs BERT | **-0.1323 [-0.1618, -0.0997]** | **0.0020** | **-0.0671 [-0.0892, -0.0438]** | **0.0020** | **-0.0583** | **0.0020** | BERT vượt trội mạnh ($p < 0.01$) |
| **H1 vs H2** | **Network-only** vs BERT | **-0.2653 [-0.2960, -0.2336]** | **0.0020** | **-0.1760 [-0.1983, -0.1529]** | **0.0020** | **-0.1524** | **0.0020** | BERT vượt trội tuyệt đối ($p < 0.01$) |
| **Linear vs LGBM** | **LGBM BERT** vs BERT + LR | **-0.0202 [-0.0396, -0.0031]** | **0.0320** | **-0.0621 [-0.0905, -0.0330]** | **0.0020** | -0.0061 | 0.4555 | BERT+LR vượt LGBM trên PR-AUC & F1@0.50 |

![Biểu đồ Paired Bootstrap Delta 95% CI so sánh các mô hình Kết hợp và Mở rộng với BERT-only](../figures/hi03_paired_delta_ci_vs_bert.png)

---

## 4. Kết quả McNemar's Test (Bảng Tiếp liên $2 \times 2$) & Phân tích Độ nhạy Độ đo

Nguồn dữ liệu chi tiết: [`artifacts_gd3_hi03/hi03_mcnemar_test_results.csv`](../artifacts_gd3_hi03/hi03_mcnemar_test_results.csv)

| Cặp so sánh (Ứng viên vs Đối chiếu) | Ngưỡng | $n_{10}$ (Ref đúng, Cand sai) | $n_{01}$ (Ref sai, Cand đúng) | Hiệu ròng ($n_{01}-n_{10}$) | $\chi^2_{\text{Edwards}}$ | $p_{\text{exact}}$ | $p_{\chi^2}$ | Đánh giá ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **F0: Raw Concat** vs BERT | $T=0.50$ | 67 | 88 | +21 | 2.5806 | 0.1079 | 0.1082 | Không ý nghĩa |
| **F0: Raw Concat** vs BERT | Val $T^*$ | 55 | 72 | +17 | 2.0157 | 0.1554 | 0.1557 | Không ý nghĩa |
| **F1: Block-L2 Early** vs BERT | $T=0.50$ | 72 | 85 | +13 | 0.9172 | 0.3382 | 0.3382 | Không ý nghĩa |
| **F1: Block-L2 Early** vs BERT | Val $T^*$ | 59 | 82 | +23 | 3.4326 | 0.0635 | 0.0639 | Không ý nghĩa |
| **F2: Late Fusion ($\alpha=0.05$)** vs BERT | $T=0.50$ | 3 | 6 | +3 | 0.4444 | 0.5078 | 0.5050 | Không ý nghĩa |
| **F2: Late Fusion ($\alpha=0.05$)** vs BERT | Val $T^*$ | 1 | 13 | +12 | 8.6429 | **0.0018** | **0.0033** | Có ý nghĩa về Accuracy (xem giải thích dưới) |
| **LGBM Combined** vs LGBM BERT | $T=0.50$ | 139 | 141 | +2 | 0.0036 | 0.9524 | 0.9523 | Không ý nghĩa |
| **LGBM Combined** vs LGBM BERT | Val $T^*$ | 187 | 330 | +143 | 39.0019 | **<0.0001** | **<0.0001** | Do lệch ngưỡng $T^*=0.31$ vs $0.27$ |
| **Ext B1 (BERT+Parent)** vs BERT | $T=0.50$ | 56 | 74 | +18 | 2.2231 | 0.1357 | 0.1360 | Không ý nghĩa |
| **Ext B1 (BERT+Parent)** vs BERT | Val $T^*$ | 85 | 68 | -17 | 1.6732 | 0.1957 | 0.1958 | Không ý nghĩa |
| **Ext B2 (Full)** vs BERT | $T=0.50$ | 98 | 112 | +14 | 0.8048 | 0.3697 | 0.3697 | Không ý nghĩa |
| **Ext B2 (Full)** vs BERT | Val $T^*$ | 74 | 133 | +59 | 16.2512 | **0.0001** | **0.0001** | Do lệch ngưỡng $T^*=0.57$ vs $0.55$ |
| **TF-IDF** vs BERT | $T=0.50$ | 605 | 784 | +179 | 22.8107 | **<0.0001** | **<0.0001** | Có ý nghĩa (TF-IDF thiên về lớp 0 → Acc cao hơn, F1 thấp hơn) |
| **Word2Vec** vs BERT | $T=0.50$ | 916 | 585 | -331 | 72.5516 | **<0.0001** | **<0.0001** | BERT vượt trội mạnh |
| **Network-only** vs BERT | $T=0.50$ | 2,214 | 569 | -1,645 | 971.1592 | **<0.0001** | **<0.0001** | BERT vượt trội tuyệt đối |

### Lý giải khoa học quan trọng: Vì sao McNemar có $p < 0.05$ ở một vài cặp tại $T^*$ trong khi Paired Bootstrap trên F1/PR-AUC lại không có ý nghĩa?
1. **Bản chất của McNemar's Test trên dữ liệu mất cân bằng 83/17:** McNemar kiểm định sự đối xứng của **tổng số lỗi phân loại trên cả hai lớp (tương ứng Accuracy)** chứ không kiểm định F1 hay PR-AUC của lớp thiểu số (Toxic = 16.96%). Ví dụ điển hình:
   * Với **Late Fusion ($\alpha=0.05$) vs BERT tại $T^* = 0.55$**, toàn bộ tập Test 5,307 mẫu chỉ có đúng **14 mẫu bất đồng** ($0.26\%$ tập Test): Late Fusion gỡ được `13` ca báo động giả (`FP → TN`, lớp đa số) nhưng mất `1` ca đúng độc hại (`TP → FN`, từ `496` xuống `495`). Vì $13$ vs $1$ rất bất đối xứng trên Accuracy, McNemar exact trả $p = 0.0018$, nhưng trên mục tiêu thực chất là phát hiện độc hại thì **$\Delta\text{F1@T*} = +0.0018$ không đạt ý nghĩa thống kê ($p = 0.0579 \ge 0.05$)** và **$\Delta\text{PR-AUC} = -0.0014$ ($p = 0.1119$)**.
   * Tương tự với **TF-IDF vs BERT tại $T = 0.50$**: TF-IDF đoán bảo thủ lớp `0` nhiều hơn nên có Accuracy cao hơn (`0.7688` vs `0.7351`, McNemar $p = 2\times 10^{-6}$), nhưng lại bỏ sót tới `476` mẫu độc hại so với `339` của BERT, khiến `F1@0.50` của TF-IDF thua BERT có ý nghĩa thống kê (`-0.0352`, $p = 0.0040$).
2. **Ảnh hưởng của chênh lệch ngưỡng $T^*$ khác nhau:** Ở cặp `LGBM Combined` ($T^*=0.31$) vs `LGBM BERT` ($T^*=0.27$) và cặp `Ext B2` ($T^*=0.57$) vs `BERT` ($T^*=0.55$), mô hình có ngưỡng cao hơn tự động dự đoán nhiều lớp đa số (`0`) hơn, làm tăng số mẫu đúng ở lớp sạch (`TN`) và kéo McNemar xuống $p < 0.001$ dù hiệu năng phát hiện độc hại (`PR-AUC`, `F1@T*`) không tăng có ý nghĩa thống kê.

---

## 5. Kết luận Khoa học Bàn giao cho Lâm (`L04`) & Nhóm

Dựa trên đồng thời 3 tầng kiểm định (`Bootstrap 95% CI`, `McNemar's Test`, `Paired Bootstrap Test`, $\alpha = 0.05$, `n_boot = 1,000`, `seed = 42`):

1. **Giả thuyết H1 (Tín hiệu ngôn ngữ là yếu tố dự báo chủ lực): ĐƯỢC ỦNG HỘ MẠNH MẼ CÓ Ý NGHĨA THỐNG KÊ.** `BERT MiniLM + LR` đạt `PR-AUC = 0.4319 [0.4014, 0.4643]`, `ROC-AUC = 0.7613 [0.7437, 0.7774]`, vượt trội có ý nghĩa thống kê ($p \le 0.004$) so với `Word2Vec`, `Network-only` và vượt `TF-IDF` trên `ROC-AUC` ($p=0.002$) và `F1` ($p=0.004$ tại $0.50$; $p=0.046$ tại $T^*$).
2. **Giả thuyết H2 (15 đặc trưng cấu trúc mạng thuần túy có năng lực dự báo độc lập): BỊ BÁC BỎ Ở MỨC TOÀN CỤC.** Khoảng tin cậy 95% của cả `Network-only + LR` (`ROC-AUC = [0.4737, 0.5147]`) và `LightGBM Network-only` (`ROC-AUC = [0.4802, 0.5200]`) đều chứa mốc ngẫu nhiên `0.5000` (và `PR-AUC` chứa mức sàn Majority `0.1696`).
3. **Giả thuyết H3 (Kết hợp ngôn ngữ + 15 đặc trưng mạng cải thiện hiệu năng so với chỉ dùng ngôn ngữ): KHÔNG ĐỦ BẰNG CHỨNG BÁC BỎ $H_0$ ($p \ge 0.05$).**
   * Mọi phương án kết hợp tuyến tính (`Raw Concat`, `Block-L2 Early Fusion`, `Late Fusion α=0.05`) và phi tuyến (`LightGBM Combined`) đều **không tạo ra cải thiện có ý nghĩa thống kê** về `PR-AUC`, `ROC-AUC` hay `F1` so với `BERT-only` (mức nhích nhẹ `+0.0010` của `Late Fusion @ 0.50` có $p = 0.2418$ và `+0.0018` tại $T^*$ có $p = 0.0579 \ge 0.05$).
   * Hướng mở rộng **Text-on-Graph** (`BERT + Parent Context`) cho tín hiệu dương về `PR-AUC` (`+0.0022` đến `+0.0037`) nhưng chưa đạt ngưỡng ý nghĩa thống kê trên tập Test 5,307 mẫu ($p = 0.258$–$0.368$). Cần tiếp tục đào sâu bằng **Error Analysis 4 chiều (`L03`)**, **Ablation Study (`H04`)** và **Subgroup Analysis (`Q03`)** để xác định xem cấu trúc mạng có tạo lợi ích cục bộ ở một nhóm hội thoại cụ thể nào hay không.
