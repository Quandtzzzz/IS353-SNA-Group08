# BỘ CÂU HỎI & ĐÁP ÁN PHẢN BIỆN BẢO VỆ FINAL (L05 – NHÓM 08)

**Đề tài:** B.9. Detecting Toxic Conversations Using Network and Language Signals (`IS353.R11`)
**Người biên tập:** Đinh Văn Lâm (`L05` – `Lamdv1504`) | **Phân công bảo vệ:** Quân (`Q05`), Hiếu (`HI05`), Hùng (`H05`), Lâm (`L04`/`L05`).

> **Nguyên tắc trả lời chung trước Hội đồng / Giảng viên:** Trả lời thẳng trọng tâm trong **30–45 giây**, dẫn đúng con số đã kiểm chứng từ `master_results_summary.csv`, `hi03_*`, `l03_*` và tuyệt đối trung thực khi `p >= 0.05`.

---

## Nhóm A: Dữ liệu & Chống Rò rỉ Đồ thị (Data & Graph Leakage)

### Câu 1: *Tại sao ở Midterm 2 tổng dữ liệu sau tiền xử lý là 24,299 mẫu nhưng tổng Train + Val + Test chỉ còn 23,414 mẫu (lệch 885 mẫu)? Nhóm đã xử lý thế nào?*
* **Phụ trách chính:** Quân (hỗ trợ: Lâm).
* **Đáp án chuẩn:** Kiểm tra cột `meta.split` trong `cad.csv` cho thấy `885` mẫu chênh lệch là các nhãn loại trừ sẵn của tác giả CAD (`exclude_bot = 568`, `exclude_lang = 316`, `exclude_image = 1`; gồm `798` Không độc hại và `87` Độc hại). Ở bản chuẩn hóa GĐ1, nhóm loại bỏ toàn bộ `885` mẫu này **trước khi dựng đồ thị tương tác**, nên tổng dữ liệu sạch khớp 100% với tổng 3 tập (`13,582 + 4,525 + 5,307 = 23,414`).
* **Minh chứng:** `artifacts_gd1_gd2/fairness_audit_report.json`, `reports/GD1_Data_Audit_Protocol.md`.

### Câu 2: *Làm sao nhóm chắc chắn không có rò rỉ dữ liệu đồ thị (`graph leakage`) giữa Train, Validation và Test?*
* **Phụ trách chính:** Quân.
* **Đáp án chuẩn:** Nhóm kiểm tra giao cắt tập `conversation_id` và xác nhận `Train (743) ∩ Val (304) = 0`, `Train ∩ Test (342) = 0`, `Val ∩ Test = 0` (`DISJOINT_ZERO_OVERLAP`). Để bảo vệ kép, pipeline tách dữ liệu theo split **trước** rồi mới dựng đồ thị `NetworkX` độc lập trên từng tập, sử dụng khóa duy nhất `utt_id` (`0` trùng lặp, thay vì `msg_id` có `295` dòng trùng title/body) kèm `validate='one_to_one'`, và chỉ `fit` các bộ biến đổi (`StandardScaler`, `TfidfVectorizer`, `Normalizer`) trên `Train`.
* **Minh chứng:** `artifacts_gd1_gd2/fairness_audit_report.json`, `notebooks/03_SNA_Group08_GD1_GD2_Colab.ipynb`.

### Câu 3: *Nhóm có chắc chắn toàn bộ siêu tham số ($C$, $\lambda$, $\alpha$) và ngưỡng quyết định ($T^*$) không bị rò rỉ từ tập Test không?*
* **Phụ trách chính:** Lâm (Fairness Audit) & Hiếu (`HI01`).
* **Đáp án chuẩn:** Tuyệt đối không. Mọi mô hình tuyến tính đều dùng chung hàm `tune_lr()` với một lưới duy nhất $C \in \{0.01, 0.1, 0.5, 1.0, 5.0\}$ (`class_weight='balanced'`) chọn theo `Validation PR-AUC`; $\lambda = 0.25$, $\alpha = 0.05$, số vòng `early_stopping` của LightGBM và ngưỡng tối ưu $T^*$ đều chỉ quét trên `Validation` (`4,525` mẫu). Tập `Test` (`5,307` mẫu) chỉ chạy đánh giá một lần cuối cùng qua `evaluate_fair()`.
* **Minh chứng:** `reports/GD1_Data_Audit_Protocol.md`, `reports/GD2_Baselines_Principled_Fusion.md`.

---

## Nhóm B: Công bằng Thực nghiệm & Hiện tượng Lệch Ngưỡng

### Câu 4: *Ở Midterm 2, nhóm báo cáo Combined hơn BERT ở Precision nhưng thua F1 (0.4341 vs 0.4430) và dùng ngưỡng 0.54 trong khi Baseline để 0.50. Bản Final sửa như thế nào?*
* **Phụ trách chính:** Hiếu.
* **Đáp án chuẩn:** Bản Final chuẩn hóa **báo cáo song song cả 2 chế độ ngưỡng** (`T = 0.50` cố định và `Val T*` dò trên `[0.10, 0.90]` của Validation) cho **tất cả 13 mô hình**, đồng thời bổ sung `PR-AUC` và `ROC-AUC` không phụ thuộc ngưỡng. Khi đặt trên cùng thước đo công bằng, cả `BERT-only`, `Raw Concat`, `Block-L2 Early` và `Late Fusion` đều hội tụ về cùng ngưỡng $T^* = 0.55$ trên Validation — chứng minh bất đối xứng ở Midterm 2 thực chất bị chi phối bởi lệch ngưỡng `0.50` vs `0.54`.
* **Minh chứng:** `artifacts_gd1_gd2/master_results_summary.csv`.

### Câu 5: *Vì sao ngưỡng tối ưu tìm trên Validation ($T^* = 0.55$) khi sang Test lại cho F1 (`0.4374`) thấp hơn ngưỡng mặc định $T = 0.50$ (`0.4438`)?*
* **Phụ trách chính:** Hiếu (`HI04`).
* **Đáp án chuẩn:** Vì tập `Validation` (`304` hội thoại) và tập `Test` (`342` hội thoại) là các cuộc hội thoại hoàn toàn độc lập (`0%` trùng lặp) với phân bố chủ đề/subreddit có dịch chuyển nhẹ (tỷ lệ lớp độc hại `17.57%` ở Val vs `16.96%` ở Test). Khi đẩy ngưỡng từ `0.50` lên `0.55`, Precision trên Test tăng (`0.3446 → 0.3626`) nhưng Recall giảm mạnh hơn (`0.6233 → 0.5511`, mất `65` TP) nên `F1` giảm nhẹ. Việc giữ nguyên $T^* = 0.55$ dù điểm Test thấp hơn thể hiện tuân thủ nghiêm ngặt kỷ luật không tune trên Test. *(Đợi ghép thêm đồ thị độ nhạy từ `HI04`.)*
* **Minh chứng:** `artifacts_gd1_gd2/master_results_summary.csv`, `reports/GD2_Baselines_Principled_Fusion.md`.

### Câu 6: *Tại sao `BERT + LR` (`PR-AUC = 0.4319`) và các mô hình chính lại có Accuracy thấp hơn `Majority Class` (`0.7351` vs `0.8304`)?*
* **Phụ trách chính:** Hiếu / Lâm.
* **Đáp án chuẩn:** Vì tập Test mất cân bằng lớp `83.04%` Không độc hại vs `16.96%` Độc hại. `Majority Class` đoán toàn bộ là `0` nên có Accuracy `0.8304` nhưng `F1 = 0.0000` và `PR-AUC = 0.1696` (vô dụng vì bỏ sót `900/900` ca độc hại). Các mô hình dùng `class_weight='balanced'` ưu tiên bắt lớp thiểu số (`Recall = 0.6233`) nên đánh đổi báo động giả làm giảm Accuracy — đúng với tiêu chí trọng tâm của bài toán là `PR-AUC` và `F1-score`.
* **Minh chứng:** `artifacts_gd1_gd2/master_results_summary.csv`.

---

## Nhóm C: Kiểm định Thống kê (`95% CI`, Paired Bootstrap & McNemar)

### Câu 7: *Kết quả `Late Fusion` nhích F1@0.50 từ `0.4438` lên `0.4448` (`+0.0010`) và F1@0.55 lên `0.4392` (`+0.0018`). Mức tăng này có đáng tin cậy không?*
* **Phụ trách chính:** Hiếu (`HI03`).
* **Đáp án chuẩn:** **Không có ý nghĩa thống kê.** Theo Paired Bootstrap `1,000` lần (`seed=42`) trên 5,307 mẫu Test, `Late Fusion (α = 0.05)` so với `BERT-only` có $\Delta\text{F1@0.50} = +0.0010\ [-0.0004, +0.0026]$ ($p = 0.2418$), $\Delta\text{F1@T*} = +0.0018\ [-0.0000, +0.0036]$ ($p = 0.0579 \ge 0.05$) và $\Delta\text{PR-AUC} = -0.0014$ ($p = 0.1119$). Mọi khoảng tin cậy 95% của hiệu số đều chứa `0`, nên chưa đủ cơ sở bác bỏ $H_0$.
* **Minh chứng:** `artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv`, `reports/GD3_HI03_Statistical_Reliability.md`.

### Câu 8: *Tại sao McNemar's Test giữa `Late Fusion` và `BERT` tại $T^* = 0.55$ lại cho $p_{\text{exact}} = 0.0018 < 0.05$, trong khi Paired Bootstrap trên F1 lại không có ý nghĩa ($p = 0.0579$)?*
* **Phụ trách chính:** Hiếu (`HI03`) & Lâm (`L03`).
* **Đáp án chuẩn:** McNemar's Test chỉ kiểm định sự bất đối xứng trên **tổng lỗi cả hai lớp (tức Accuracy)** của bảng $2 \times 2$, không kiểm định `F1` hay `PR-AUC` của lớp độc hại thiểu số. Error Analysis `L03` chỉ ra tại $T^* = 0.55$ chỉ có đúng **14/5,307** mẫu bất đồng (`0.26%` tập Test): `Late Fusion` gỡ được `13` ca `FP→TN` (lớp đa số) và mất `1` ca `TP→FN` (`cad_24533`). Tỷ lệ `13 vs 1` làm McNemar trả $p = 0.0018$ về Accuracy, nhưng không tạo cải thiện có ý nghĩa về phát hiện độc hại.
* **Minh chứng:** `artifacts_gd3_hi03/hi03_mcnemar_test_results.csv`, `artifacts_gd3_l03/l03_all_flips_late_fusion.csv`.

---

## Nhóm D: Phân tích Sâu (`RQ2`, Linear vs Non-linear, Error Analysis & Ablation)

### Câu 9: *Tại sao ở Midterm 2 nhóm từng nhận định Network-only "vớt được 59.94% lỗi bỏ sót của BERT", nhưng nay lại kết luận Network-only ngang mức ngẫu nhiên?*
* **Phụ trách chính:** Quân (`Q03`) & Lâm (`L04`).
* **Đáp án chuẩn:** Trên bản chuẩn hóa GĐ2 tại $T = 0.50$, `Network-only` gắn nhãn độc hại cho `201/339` ca BERT bỏ sót (`59.29%`), nhưng đồng thời gắn nhãn độc hại cho tới `3,267/5,307` mẫu toàn tập Test (`61.56%`, phát sinh `2,709` báo động giả). Tính hệ số nâng hiệu quả $\text{Lift} = 59.29\% / 61.56\% = 0.963\times < 1.0$, kết hợp `PR-AUC = 0.1666 [0.1547, 0.1822]` và `ROC-AUC = 0.4944 [0.4737, 0.5147]` chứa trọn mốc đoán mò. Điều này chứng minh độ phủ `~59%` là do lưới đoán quá rộng chứ không phải năng lực phân tách độc hại.
* **Minh chứng:** `reports/GD2_Baselines_Principled_Fusion.md`, `artifacts_gd3_hi03/hi03_bootstrap_95ci_summary.csv`.

### Câu 10: *Có phải vì dùng Logistic Regression tuyến tính nên không khai thác được tương tác phi tuyến giữa Text và Network không?*
* **Phụ trách chính:** Hùng (`H03`) & Lâm (`L04`).
* **Đáp án chuẩn:** Nhóm đã chạy đối chứng phi tuyến bằng **LightGBM** (`early_stopping=40` trên Validation) cho cả 3 nhánh: `LGBM Network-only` vẫn đứng ở `PR-AUC = 0.1693`, `ROC-AUC = 0.5004` (ngang ngẫu nhiên); và `LGBM Combined` (`PR-AUC = 0.4091`, `F1@0.50 = 0.3596`) không vượt mà còn giảm `F1@0.50` có ý nghĩa `-0.0221` ($p = 0.0360$) so với `LGBM BERT-only` (`0.4117`, `0.3817`). Điều này chứng minh nút thắt nằm ở **chất lượng biểu diễn của 15 đặc trưng đồ thị tĩnh**, không phải do thiếu phi tuyến.
* **Minh chứng:** `artifacts_gd1_gd2/master_results_summary.csv`, `artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv`.

### Câu 11: *Khi kết hợp Block-L2 Early Fusion ($\lambda=0.25$) với BERT, cụ thể mô hình đã sửa những lỗi nào và làm hỏng những ca nào?*
* **Phụ trách chính:** Lâm (`L03`).
* **Đáp án chuẩn:** Trên `157` mẫu đổi nhãn tại $T = 0.50$, `Block-L2` gỡ được `71` `FP→TN` (như tiêu đề bài gốc trung tính chứa từ nhạy cảm `cad_26558`: *"Alex Jones on Trial \| What's Wrong with Zionism?"*) nhưng phát sinh `44` `TN→FP` mới (như tranh luận lý lẽ bình thường `cad_10736` hay meme vô hại `cad_7324`); cứu được `14` `FN→TP` ở nhánh sâu (như mỉa mai `cad_22708`, lách từ `cad_22784`) nhưng làm rơi `28` `TP→FN` là bài gốc độc hại hiển ngôn (`cad_20644`: *"FUCK YOU! CUNT!"*). Nguyên nhân là cơ chế thiên lệch: phạt bài gốc/thread nhỏ ($\Delta p \approx -0.075$) và đẩy điểm nhánh sâu/thread đông ($\Delta p \approx +0.030$).
* **Minh chứng:** `artifacts_gd3_l03/l03_transition_matrix_summary.csv`, `l03_curated_12_examples_early_l2.csv`, `reports/GD3_L03_Error_Analysis.md`.

### Câu 12: *Trong 5 nhóm đặc trưng mạng, nhóm nào đóng góp mạnh nhất và liệu có thể tối ưu thêm trọng số để ép Combined vượt BERT không?*
* **Phụ trách chính:** Hùng (`H04`) & Lâm (`L04`).
* **Đáp án chuẩn:** Nhóm tuân thủ nguyên tắc không tune trên Test để ép điểm. Phân tích trọng số `Network-only` và hồ sơ cấu trúc `L03` cho thấy **Nhóm Reply Tree (`is_root_comment`, `reply_tree_depth`)**, **Nhóm Conversation Scale (`conv_total_utterances`, `speaker_dominance`)** và **PageRank** chi phối mạnh nhất vùng đảo nhãn biên, còn đặc trưng bậc tương tác (`out_degree_unw`, `pair_reply_count`) mang dấu dương cao nhất. Kết quả định lượng từng nhóm `ΔPR-AUC` sẽ trình bày từ bảng Leave-One-Network-Group-Out Ablation (`H04`). *(Đợi ghép số liệu cụ thể từ `H04`.)*
* **Minh chứng:** `reports/GD4_L04_Discussion_Conclusion_Limitations.md` *(và bảng Ablation `H04` khi ghép)*.

---

## Nhóm E: Mở rộng Text-on-Graph, Demo & Định hướng Tương lai

### Câu 13: *Thử nghiệm mở rộng `Text-on-Graph` (BERT + Parent Context) có ý nghĩa gì dù p-value chưa đạt 0.05?*
* **Phụ trách chính:** Lâm (`L04`) & Quân.
* **Đáp án chuẩn:** `Ext B1 (BERT + Parent Context)` nâng `Test PR-AUC` từ `0.4319` lên `0.4341` ($p=0.3676$) và `F1@T*` lên `0.4424` ($\Delta\text{TP}=+17$ trên `L03`). Dù chưa vượt ngưỡng ý nghĩa thống kê trên $5{,}307$ mẫu, đây là **hướng duy nhất** cải thiện đồng thời `PR-AUC` và `F1@T*`; ngược lại khi nhét thêm 15 đặc trưng mạng tĩnh vào (`Ext B2`), `F1@T*` giảm có ý nghĩa thống kê `-0.0157` ($p=0.0040$). Điều đó khẳng định tín hiệu bổ trợ nằm ở **ngữ nghĩa của tin nhắn cha (`reply_to`)**, không phải hình học đếm bậc.
* **Minh chứng:** `artifacts_gd3_hi03/hi03_paired_bootstrap_results.csv`, `artifacts_gd3_l03/l03_transition_matrix_summary.csv`.

### Câu 14: *Demo của nhóm minh họa được những gì cho hội đồng thấy rõ bản chất kết quả?*
* **Phụ trách chính:** Hùng (`H05`) & Lâm (`L03`).
* **Đáp án chuẩn:** Demo cho phép chọn trực tiếp các `conversation_id` trong tập Test, dựng đồ thị tương tác `speaker–reply_to` và so sánh xác suất 3 nhánh (`BERT`, `Network`, `Combined`). Nhóm đã chuẩn bị sẵn `8` hội thoại đối chứng từ `L03`: `Conv 3` & `Conv 4` (tham chiếu RQ2), `Conv 1123` & `Conv 618` (ca `FN→TP` cứu được), `Conv 815` (ca `TP→FN` bị root phạt), `Conv 564` (`FP→TN`), và `Conv 735`, `Conv 1071` (`TN→FP` tranh luận lành mạnh). *(Đợi hoàn thiện app Demo từ `H05`.)*
* **Minh chứng:** `artifacts_gd3_l03/l03_demo_conversations_handoff.csv`.

### Câu 15: *Nếu được tiếp tục phát triển đề tài sau môn học, nhóm sẽ làm gì để khắc phục việc H3 chưa đạt ý nghĩa thống kê?*
* **Phụ trách chính:** Lâm (`L04`).
* **Đáp án chuẩn:** Thay vì ghép vector 384D đóng băng với 15 biến đếm tĩnh, hướng đi cốt lõi gồm 3 bước: (1) Dùng **GNN (GAT/GraphSAGE)** với đặc trưng nút là văn bản fine-tune theo ngữ cảnh chuỗi trả lời (`BERT + Parent Context`); (2) Mô hình hóa **thái độ/lập trường của cạnh `reply_to`** (đồng thuận vs công kích, khoảng cách thời gian) để tách tranh luận lành mạnh khỏi công kích hội đồng; (3) **Subreddit-aware calibration** để tránh phạt oan các bài gốc độc hại trên thread ngắn.
* **Minh chứng:** `reports/GD4_L04_Discussion_Conclusion_Limitations.md`.
