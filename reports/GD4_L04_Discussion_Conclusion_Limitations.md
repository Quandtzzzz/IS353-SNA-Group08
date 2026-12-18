# BÁO CÁO GIAI ĐOẠN 4 – CÔNG VIỆC L04: THẢO LUẬN, KẾT LUẬN (RQ1–RQ4, H1–H3), HẠN CHẾ & HƯỚNG PHÁT TRIỂN

**Đề tài:** B.9. Detecting Toxic Conversations Using Network and Language Signals\
**Môn học:** Mạng xã hội – IS353.R11 (Nhóm 08)\
**Phụ trách:** Đinh Văn Lâm (`L04` – `Lamdv1504`)\
**Nguồn bằng chứng kiểm toán:** [`artifacts_gd1_gd2/`](../artifacts_gd1_gd2/), [`artifacts_gd3_hi03/`](../artifacts_gd3_hi03/), [`artifacts_gd3_l03/`](../artifacts_gd3_l03/) (tập Test cố định $N = 5{,}307$ mẫu thuộc $342$ hội thoại độc lập; $4{,}407$ Không độc hại và $900$ Độc hại = $16.96\%$).

---

## 1. Tổng hợp Toàn cảnh Bằng chứng Thực nghiệm (GĐ1–GĐ3)

Bảng tổng hợp dưới đây kết nối trực tiếp kết quả công bằng từ GĐ2 ([`master_results_summary.csv`](../artifacts_gd1_gd2/master_results_summary.csv)), khoảng tin cậy và kiểm định cặp `HI03` ([`hi03_bootstrap_95ci_summary.csv`](../artifacts_gd3_hi03/hi03_bootstrap_95ci_summary.csv), [`hi03_paired_bootstrap_results.csv`](../artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv)), cùng phân tích chuyển đổi 4 chiều `L03` ([`l03_transition_matrix_summary.csv`](../artifacts_gd3_l03/l03_transition_matrix_summary.csv)):

| Nhóm mô hình | Test PR-AUC [95% CI] | Test ROC-AUC [95% CI] | F1@0.50 [95% CI] | F1@Val $T^*$ [95% CI] | $\Delta$PR-AUC vs Ref ($p$) | $\Delta$F1@0.50 ($p$) | Đổi nhãn `L03` ($T=0.50$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B1: Majority Class** | 0.1696 [0.1598, 0.1796] | 0.5000 [0.5000, 0.5000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | — | — | Sàn lớp đa số (`Acc=0.8304`) |
| **B2.1: TF-IDF + LR** | 0.4089 [0.3776, 0.4402] | 0.7128 [0.6924, 0.7319] | 0.4087 [0.3822, 0.4330] | 0.4110 [0.3843, 0.4345] | -0.0230 ($p=0.1299$) | **-0.0352 ($p=0.0040$)** | — |
| **B2.2: Word2Vec + LR** | 0.2997 [0.2766, 0.3267] | 0.6891 [0.6700, 0.7072] | 0.3767 [0.3540, 0.3983] | 0.3791 [0.3577, 0.4006] | **-0.1323 ($p=0.0020$)** | **-0.0671 ($p=0.0020$)** | — |
| **B2.3: BERT MiniLM + LR (Ref)** | **0.4319 [0.4014, 0.4643]** | **0.7613 [0.7437, 0.7774]** | 0.4438 [0.4197, 0.4660] | 0.4374 [0.4111, 0.4619] | Mốc chuẩn | Mốc chuẩn | `TP=561, FP=1,067, FN=339` |
| **B3: Network-only (15D) + LR** | 0.1666 [0.1547, 0.1822] | 0.4944 [0.4737, 0.5147] | 0.2678 [0.2507, 0.2847] | 0.2850 [0.2696, 0.2991] | **-0.2653 ($p=0.0020$)** | **-0.1760 ($p=0.0020$)** | `Lift=0.963x` (201/339 vs 61.56%) |
| **F0: Raw Concat (399D) + LR** | 0.4290 [0.3989, 0.4619] | 0.7585 [0.7407, 0.7745] | 0.4386 [0.4148, 0.4608] | 0.4352 [0.4097, 0.4605] | -0.0029 ($p=0.2757$) | -0.0052 ($p=0.1878$) | $\Delta\text{TP}=-20, \Delta\text{FP}=-41$ (`155` ca) |
| **F1: Block-L2 Early ($\lambda=0.25$)** | 0.4306 [0.4005, 0.4630] | 0.7594 [0.7412, 0.7757] | 0.4399 [0.4159, 0.4622] | 0.4348 [0.4097, 0.4592] | -0.0013 ($p=0.6194$) | -0.0039 ($p=0.3716$) | $\Delta\text{TP}=-14, \Delta\text{FP}=-27$ (`157` ca) |
| **F2: Late Fusion ($\alpha=0.05$)** | 0.4306 [0.4001, 0.4638] | 0.7610 [0.7432, 0.7773] | **0.4448 [0.4207, 0.4666]** | **0.4392 [0.4130, 0.4636]** | -0.0014 ($p=0.1119$) | +0.0010 ($p=0.2418$) | $\Delta\text{TP}=+1, \Delta\text{FP}=-2$ (`9` ca) |
| **LGBM: BERT-only (384D)** | 0.4117 [0.3792, 0.4462] | 0.7512 [0.7325, 0.7674] | 0.3817 [0.3519, 0.4122] | 0.4313 [0.4048, 0.4535] | **-0.0202 ($p=0.0320$)** | **-0.0621 ($p=0.0020$)** | `Val T*=0.27` (lệch phân bố) |
| **LGBM: Network-only (15D)** | 0.1693 [0.1567, 0.1830] | 0.5004 [0.4802, 0.5200] | 0.2661 [0.2493, 0.2831] | 0.2702 [0.2528, 0.2863] | — | — | Ngang ngẫu nhiên |
| **LGBM: Combined (399D)** | 0.4091 [0.3792, 0.4426] | 0.7491 [0.7315, 0.7651] | 0.3596 [0.3301, 0.3899] | 0.4341 [0.4079, 0.4588] | -0.0026 ($p=0.7193$)* | **-0.0221 ($p=0.0360$)**\* | $\Delta\text{TP}=-27, \Delta\text{FP}=-29$ (`280` ca)\* |
| **Ext B1: BERT + Parent** | 0.4341 [0.4029, 0.4653] | 0.7611 [0.7433, 0.7771] | 0.4417 [0.4179, 0.4640] | 0.4424 [0.4178, 0.4657] | +0.0022 ($p=0.3676$) | -0.0022 ($p=0.5455$) | $\Delta\text{TP}=+17, \Delta\text{FP}=+34$ (`@T*`) |
| **Ext B2: BERT + Parent + Net** | **0.4357 [0.4056, 0.4674]** | 0.7593 [0.7412, 0.7755] | 0.4364 [0.4134, 0.4589] | 0.4268 [0.4011, 0.4519] | +0.0037 ($p=0.2577$) | -0.0074 ($p=0.1199$) | $\Delta\text{TP}=-43, \Delta\text{FP}=-102$ (`@T*`) |

*\*Ghi chú:* `LGBM Combined` được đối chiếu cặp trực tiếp với `LGBM BERT-only` trong `HI03` và `L03`.

---

## 2. Trả lời Khoa học cho 4 Câu hỏi Nghiên cứu (`RQ1` – `RQ4`)

### 2.1. `RQ1`: *Language features có hiệu quả như thế nào trong việc phát hiện toxic interactions trên CAD?*
* **Kết luận dứt khoát:** Tín hiệu ngôn ngữ là **trụ cột dự báo chủ lực** trên CAD, trong đó biểu diễn ngữ cảnh câu **BERT (`all-MiniLM-L6-v2` 384D) + Logistic Regression** đạt hiệu năng cao nhất và ổn định nhất.
* **Bằng chứng định lượng & thống kê:**
  * `BERT + LR` đạt `Test PR-AUC = 0.4319 [0.4014, 0.4643]` (gấp **2.55 lần** mức sàn ngẫu nhiên `0.1696`) và `Test ROC-AUC = 0.7613 [0.7437, 0.7774]`, với `F1@0.50 = 0.4438 [0.4197, 0.4660]`.
  * Trên kiểm định Paired Bootstrap (`HI03`), `BERT + LR` vượt trội có ý nghĩa thống kê trước `Word2Vec + LR` trên tất cả độ đo ($\Delta\text{PR-AUC} = +0.1323$, $\Delta\text{F1@0.50} = +0.0671$, đều có $p = 0.0020$), vượt `Network-only + LR` ($p = 0.0020$), và vượt `TF-IDF + LR` có ý nghĩa trên `ROC-AUC` ($+0.0484, p = 0.0020$), `F1@0.50` ($+0.0352, p = 0.0040$) và `F1@T*` ($+0.0263, p = 0.0460$).
  * Mô hình tuyến tính `BERT + LR` cũng vượt mô hình cây phi tuyến `LightGBM BERT-only` có ý nghĩa thống kê về `PR-AUC` ($+0.0202, p = 0.0320$) và `F1@0.50` ($+0.0621, p = 0.0020$), cho thấy ranh giới tuyến tính trên không gian embedding dày 384D tổng quát hóa sang tập hội thoại mới tốt hơn chia cắt trục tọa độ của cây quyết định.

### 2.2. `RQ2`: *Network features xây dựng từ cấu trúc `speaker–reply_to` có giá trị dự báo độc lập hay không?*
* **Kết luận dứt khoát:** **Không.** Khi đứng độc lập trên các cuộc hội thoại hoàn toàn mới ở tập Test (`0%` giao cắt `conversation_id`), 15 đặc trưng cấu trúc mạng thuần túy chỉ cho năng lực phân tách **ngang mức đoán ngẫu nhiên**.
* **Bằng chứng định lượng & thống kê:**
  * `Baseline 3: Network-only + LR` chỉ đạt `Test PR-AUC = 0.1666 [0.1547, 0.1822]` và `Test ROC-AUC = 0.4944 [0.4737, 0.5147]`. Khoảng tin cậy 95% của cả hai chỉ số **chứa trọn mức đoán mò** (`PR-AUC = 0.1696`, `ROC-AUC = 0.5000`).
  * Ngay cả khi thay bằng mô hình phi tuyến `LightGBM Network-only`, hiệu năng vẫn đứng yên ở `PR-AUC = 0.1693 [0.1567, 0.1830]` và `ROC-AUC = 0.5004 [0.4802, 0.5200]`, loại trừ giả thuyết rằng thất bại chỉ do bộ phân loại tuyến tính.
* **Đính chính thẳng thắn "ảo giác điểm mù" từ Midterm 2:**
  * Tại ngưỡng $T = 0.50$, `BERT-only` bỏ sót `339` mẫu độc hại (`FN`), trong đó `Network-only` gắn nhãn dương tính cho `201` mẫu (`59.29%`). Tuy nhiên, trên toàn bộ `5,307` mẫu Test, `Network-only` gắn nhãn dương tính cho tới `3,267` mẫu (`61.56%`, phát sinh `2,709` báo động giả).
  * Hệ số nâng hiệu quả thực tế đạt:
    $$
    \text{Lift} = \frac{59.29\%}{61.56\%} = 0.963\times < 1.0
    $$
    Con số này chứng minh tỷ lệ phủ $\approx 59.3\%$ không phải khả năng "giải cứu điểm mù", mà đơn thuần là hệ quả của việc mô hình quét lưới dương tính quá rộng trên các hội thoại có mật độ tương tác cao (như `Conv 3` thảo luận lành mạnh trên `r/conspiracy`).
  * *(Mốc tích hợp `Q03`: Sẽ đối chiếu bổ sung bảng Subgroup Analysis theo 3 nhãn CAD và `reply_tree_depth` của Quân khi hoàn tất.)*

### 2.3. `RQ3`: *Việc bổ sung network features vào language features có cải thiện hiệu năng so với Text-only model hay không?*
* **Kết luận dứt khoát:** **Không tạo ra cải thiện có ý nghĩa thống kê** trên tập Test toàn cục ($p \ge 0.05$ ở mọi phương án kết hợp tuyến tính, phi tuyến và mở rộng). Mức chênh lệch nhỏ ở Midterm 2 thực chất đến từ lệch ngưỡng ($0.50$ vs $0.54$).
* **Bằng chứng định lượng & cơ chế từ `HI03` và `L03`:**
  1. **Thước đo không phụ thuộc ngưỡng (`PR-AUC`, `ROC-AUC`):** Cả `Raw Concat` (`0.4290`, $p=0.2757$), `Block-L2 Early Fusion` (`0.4306`, $p=0.6194$), `Late Fusion` (`0.4306`, $p=0.1119$) và `LightGBM Combined` (`0.4091` vs `0.4117`, $p=0.7193$) đều có `Test PR-AUC` **thấp hơn nhẹ** so với `BERT-only` (`0.4319`). Đường cong trộn $\alpha \in [0, 1]$ cho thấy `Test PR-AUC` giảm đơn điệu khi tăng trọng số mạng, buộc Validation chọn $\alpha^* = 0.05$ (`95%` BERT + `5%` Network).
  2. **Giải mã hiện tượng biên hẹp của `Late Fusion (α = 0.05)` (`L03`):** Dù `F1@0.50` nhích `+0.0010` ($p=0.2418$) và `F1@T*` nhích `+0.0018` ($p=0.0579 \ge 0.05$), bảng `L03` chứng minh `Late Fusion` chỉ làm đổi nhãn đúng **9/5,307** mẫu ở $T=0.50$ (`1 FN→TP`, `0 TP→FN`, `5 FP→TN`, `3 TN→FP`) và **14/5,307** mẫu ở $T^*=0.55$ (`0 FN→TP`, `1 TP→FN`, `13 FP→TN`, `0 TN→FP`). Lý do `McNemar` tại $T^*=0.55$ trả $p_{\text{exact}} = 0.0018$ là vì McNemar đo tổng lỗi cả hai lớp (Accuracy bị chi phối bởi 13 ca `FP→TN` lớp đa số), chứ không chứng minh khả năng phát hiện độc hại tăng lên.
  3. **Giải mã đánh đổi Precision/Recall của `Block-L2 Early Fusion (λ = 0.25)` (`L03`):** Trên 157 mẫu đảo nhãn tại $T=0.50$, mô hình gỡ được `71` báo động giả (`FP→TN`, $\Delta\text{FP}=-27$) nhưng làm rơi `28` mẫu độc hại thật (`TP→FN`, gấp đôi `14` ca cứu được `FN→TP`, khiến $\Delta\text{TP}=-14$). Nguyên nhân gốc rễ là cơ chế **Root/Small-Thread Downweight ($\Delta p \approx -0.075$) vs. Deep/Crowded-Thread Upweight ($\Delta p \approx +0.030$)**: mạng phạt các bài gốc/thread ít người (gỡ tiêu đề tin tức trung tính như `cad_26558`, nhưng làm mất cả bài gốc chửi thề nặng như `cad_20644`) và đẩy điểm ở nhánh sâu đông người (cứu được vài ca mỉa mai/lách từ như `cad_22708`, `cad_22784`, nhưng tạo `44` báo động giả mới trên tranh luận lý lẽ bình thường như `cad_10736` và meme vô hại như `cad_7324`).
  4. **Tín hiệu triển vọng từ ngữ cảnh văn bản cha (`Text-on-Graph`):** `Ext B1: BERT + Parent Context` đạt `PR-AUC = 0.4341` ($\Delta=+0.0022$, $p=0.3676$) và `F1@T* = 0.4424` ($\Delta=+0.0050$, $p=0.3417$; $\Delta\text{TP}=+17$). Khi thêm 15 đặc trưng mạng tĩnh vào (`Ext B2`), `PR-AUC` đạt `0.4357` ($p=0.2577$) nhưng `F1@T*` giảm có ý nghĩa thống kê `-0.0157` so với `Ext B1` ($p=0.0040$, $\Delta\text{TP}=-43$). Điều này gợi ý **ngữ nghĩa của tin nhắn cha trên cạnh `reply_to`** hữu ích hơn các chỉ số hình học đồ thị thuần túy.

### 2.4. `RQ4`: *Những network features nào đóng góp nhiều nhất cho khả năng phát hiện toxic interactions?*
* **Trạng thái nghiệm thu:** Bảng **Leave-One-Network-Group-Out Ablation Study** chính thức trên 5 nhóm đặc trưng mạng đang chờ đồng đội Hùng (`H04`) bàn giao/merge lên `main` (`[Chờ ghép từ H04]`).
* **Bằng chứng định lượng đã quan sát được từ GĐ2 và `L03` (căn cứ hiện có):**
  1. **Trọng số 15 đặc trưng của `Network-only LR` (GĐ2):**
     * *Nhóm đẩy dương mạnh cho lớp Độc hại:* `net_speaker_out_degree_unw` (`+0.2078`, số bình luận người dùng gửi đi), `net_pair_reply_count` (`+0.1260`, tần suất trả lời lặp lại theo cặp), `net_speaker_in_degree_unw` (`+0.1092`, số lượt người khác phản hồi lại).
     * *Nhóm kéo âm mạnh về lớp Sạch:* `net_speaker_out_degree_w` (`-0.2410`), `net_speaker_dominance` (`-0.1075`, mức độ chi phối hội thoại), `net_speaker_pagerank` (`-0.1052`), `net_speaker_in_degree_w` (`-0.1018`), `net_conv_total_utterances` (`-0.0849`), `net_dyadic_intensity` (`-0.0712`), `net_reply_tree_depth` (`-0.0481`), `net_is_root_comment` (`-0.0304`).
  2. **Tác động thực tế ở tầng quyết định (`L03`):** Trong `Block-L2 Early Fusion`, sự kết hợp giữa **Nhóm 4 (Reply Tree: `is_root_comment`, `reply_tree_depth`)** và **Nhóm 5 (Conversation Scale: `conv_total_utterances`, `speaker_dominance`)** cùng **Nhóm 2 (`speaker_pagerank`)** tạo ra lực phân tách mạnh nhất trên vùng ranh giới xác suất: nhóm bị kéo giảm mạnh (`FP→TN` và `TP→FN`, $\Delta p \approx -0.075$) có `35.7%–50.7%` là `root=1`, `pagerank` trung bình `0.374–0.405` và `speaker_dominance` `0.269–0.303`, trong khi nhóm bị đẩy tăng (`FN→TP` và `TN→FP`, $\Delta p \approx +0.028$–$0.031$) có `0.0%` `root`, `depth` trung bình `2.48–2.64` và `conv_total_utterances` `58.2–73.1`.
  3. **Ý nghĩa khoa học:** Ngay cả nhóm đặc trưng đóng góp mạnh nhất vẫn chỉ đo **vị trí hình học và mật độ tương tác**, chưa nắm bắt được nội dung thù địch của các cạnh phản hồi — do đó cần đối chiếu với bảng `ΔPR-AUC` / `ΔF1` từng nhóm từ `H04` để chốt xếp hạng đóng góp chính thức cho RQ4.

---

## 3. Chốt Trạng thái Kiểm định 3 Giả thuyết (`H1` – `H3`)

| Giả thuyết | Nội dung phát biểu | Trạng thái kết luận | Căn cứ định lượng & Thống kê (`α = 0.05`) |
| :--- | :--- | :---: | :--- |
| **H1** | Language features chứa thông tin hữu ích để phân biệt các lớp toxic interaction. | **ĐƯỢC ỦNG HỘ MẠNH MẼ** | `BERT MiniLM + LR` đạt `PR-AUC = 0.4319 [0.4014, 0.4643]`, `ROC-AUC = 0.7613 [0.7437, 0.7774]` (gấp $2.55\times$ sàn ngẫu nhiên); vượt `Word2Vec` & `Network-only` ($p=0.0020$), vượt `TF-IDF` trên `ROC-AUC` ($p=0.0020$) và `F1` ($p \le 0.0460$). |
| **H2** | Network features chứa thông tin dự đoán độc lập liên quan đến toxic interaction. | **BỊ BÁC BỎ Ở MỨC TOÀN CỤC** | `Network-only + LR` (`PR-AUC = 0.1666 [0.1547, 0.1822]`, `ROC-AUC = 0.4944 [0.4737, 0.5147]`) và `LGBM Network` (`ROC-AUC = 0.5004 [0.4802, 0.5200]`) chứa trọn mốc ngẫu nhiên; tỷ lệ phủ `59.29%` chỉ đạt `Lift = 0.963x < 1.0`. |
| **H3** | Việc bổ sung network features vào language features cải thiện hiệu năng so với Text-only model. | **CHƯA ĐỦ BẰNG CHỨNG BÁC BỎ $H_0$** | Mọi phương án kết hợp tuyến tính (`Raw Concat`, `Block-L2`, `Late Fusion`) và phi tuyến (`LGBM Combined`) đều có `p >= 0.05` trên `PR-AUC`, `ROC-AUC`, `F1` (hoặc giảm có ý nghĩa như `LGBM` tại `T=0.50`, $p=0.0360$). `Ext B1` (`+Parent`) có xu hướng dương chưa đạt ngưỡng ý nghĩa ($p=0.3676$). |

---

## 4. Hạn chế của Nghiên cứu (Limitations)

1. **Giới hạn đồ thị cục bộ theo từng cuộc hội thoại (`conversation-scoped static graph`):** Do các tập `Train/Val/Test` hoàn toàn rời nhau theo `conversation_id` để chống rò rỉ dữ liệu, đồ thị `speaker–reply_to` chỉ mô tả tương tác cục bộ bên trong một bài đăng (trung bình chỉ vài chục bình luận), không phản ánh được lịch sử hành vi dài hạn của người dùng xuyên suốt nhiều chủ đề/subreddit khác nhau.
2. **Đặc trưng mạng thuần túy vô cảm với ngữ nghĩa cạnh (Semantic-agnostic structural features):** 15 chỉ số NetworkX chỉ đo tần suất, bậc và độ sâu, không phân biệt được hai cấu trúc hình học giống hệt nhau giữa một chuỗi *tranh luận khoa học sôi nổi* (`cad_10736`) và một chuỗi *công kích hội đồng độc hại* (`cad_24555`).
3. **Chưa khai thác mô hình đồ thị nội sinh (End-to-end GNN) và chưa fine-tune BERT:** Toàn bộ thí nghiệm dùng embedding đóng băng từ `all-MiniLM-L6-v2` (384D) kết hợp `LogisticRegression` hoặc `LightGBM`, chưa tối ưu đồng thời trọng số ngôn ngữ và cấu trúc lan truyền qua Graph Attention Networks (GAT) hay GraphSAGE như hướng tiếp cận của Nouri et al. (2025).
4. **Hiện tượng dịch chuyển phân bố ngưỡng giữa Validation và Test:** Ở hầu hết mô hình mạnh (`BERT`, `Early L2`, `Late Fusion`), ngưỡng tối ưu trên `Validation` là $T^* = 0.55$, nhưng khi áp sang `Test` lại cho `F1@0.55` (`0.4348–0.4392`) thấp hơn `F1@0.50` (`0.4399–0.4448`), phản ánh sự khác biệt phân bố chủ đề giữa 304 hội thoại Validation và 342 hội thoại Test (đặc biệt độ nhạy từ khóa ở một số subreddit như `r/conspiracy`, `r/smuggies`).
5. **Giới hạn của dữ liệu nhãn CAD:** Một phần bình luận phụ thuộc vào ngữ cảnh bên ngoài chuỗi đã lưu (ví dụ hình ảnh/meme liên kết ngoài Reddit hoặc `meta.annotation_Context` là `PreviousContent`), trong khi bài toán phân loại nhị phân gộp 3 lớp lạm dụng (`Identity`, `Person`, `Affiliation`) thành một nhãn chung làm mất độ phân giải theo đối tượng bị công kích.

---

## 5. Hướng Phát triển Tương lai (Future Work)

1. **Chuyển từ Network Features tĩnh sang Text-on-Graph & GNN (GAT / GraphSAGE):** Kết quả `Ext B1: BERT + Parent Context` (`PR-AUC = 0.4341` so với `0.4319`) và các ca `L03` như `cad_22784` (`"*super reatard"` trả lời `"Its jojo you retard"`) chứng minh ngữ nghĩa của tin nhắn cha giúp giải mã bình luận ngắn/lách từ. Bước tiếp theo là huấn luyện **Graph Attention Network (GAT)** với node feature là vector văn bản được fine-tune theo ngữ cảnh chuỗi trả lời để học cơ chế lan truyền độc hại trên cây hội thoại.
2. **Mô hình hóa chuỗi hội thoại theo thời gian & thái độ cạnh (`Signed/Stance Reply Edges`):** Bổ sung đặc trưng tương đồng ngữ nghĩa, độ lệch lập trường (stance/disagreement) và khoảng cách thời gian giữa bình luận con và cha trên cạnh `reply_to` để phân tách *thảo luận đồng thuận/tranh luận lý lẽ* khỏi *công kích thù địch*.
3. **Hiệu chỉnh xác suất theo cộng đồng (`Subreddit-aware Calibration`):** Giải quyết trực tiếp tình trạng phạt bài gốc quá mức ở một số subreddit tin tức/thảo luận (cơ chế `Root Downweight` phát hiện ở `L03`) bằng chuẩn hóa ngưỡng hoặc prior theo từng cộng đồng.
4. **Khai phá phân lớp chi tiết (Multi-label / Subgroup-aware):** Huấn luyện riêng biệt hoặc đa nhiệm cho 3 loại lạm dụng gốc của CAD (`IdentityDirectedAbuse`, `PersonDirectedAbuse`, `AffiliationDirectedAbuse`) nhằm kiểm tra xem tín hiệu đối thoại cặp đôi có hiệu quả đặc thù cho nhóm công kích cá nhân (`PersonDirectedAbuse`) hay không.
