# BÁO CÁO GIAI ĐOẠN 3 – CÔNG VIỆC L03: ERROR ANALYSIS 4 CHIỀU & PHÂN TÍCH MẪU HỘI THOẠI

**Đề tài:** B.9. Detecting Toxic Conversations Using Network and Language Signals\
**Môn học:** Mạng xã hội – IS353.R11 (Nhóm 08)\
**Phụ trách:** Lâm (`L03` – `Lamdv1504`)\
**Mục tiêu công việc:** Thực hiện phân tích lỗi 4 chiều trực tiếp giữa mô hình ngôn ngữ đối chiếu (`BERT MiniLM + LR`) và các mô hình kết hợp (`Late Fusion`, `Block-L2 Early Fusion`, `Raw Concat`, `LightGBM Combined`, và mở rộng `Text-on-Graph`), tính hiệu số lợi ích ròng ($\Delta\text{TP}, \Delta\text{FP}$), trích xuất ví dụ hội thoại thực tế từ tập Test, giải mã cơ chế tác động của 15 đặc trưng mạng và bàn giao dữ liệu cho Demo (`H05`) cùng Thảo luận (`L04`).

---

## 1. Thiết kế Error Analysis 4 chiều & Kiểm toán Toàn vẹn

Toàn bộ phân tích được thực thi trực tiếp trên nguồn dự đoán đã kiểm toán từ GĐ2 ([`artifacts_gd1_gd2/master_test_predictions.csv`](../artifacts_gd1_gd2/master_test_predictions.csv), $N = 5{,}307$ mẫu Test thuộc $342$ cuộc hội thoại độc lập — gồm $4{,}407$ Không độc hại và $900$ Độc hại, tỷ lệ $16.96\%$) thông qua module tái sử dụng [`scripts/error_analysis_utils.py`](../scripts/error_analysis_utils.py), script chính [`scripts/l03_error_analysis.py`](../scripts/l03_error_analysis.py) và notebook [`notebooks/05_L03_Error_Analysis.ipynb`](../notebooks/05_L03_Error_Analysis.ipynb):

1. **Phân rã 4 nhóm đảo nhãn (4-Way Error Analysis):** Với mỗi cặp `(Ref, Cand)` ở cùng chuẩn ngưỡng (`T = 0.50` hoặc `Val T*`), mỗi mẫu Test được ánh xạ duy nhất vào một trong 4 ô giữ nguyên (`TP→TP`, `FN→FN`, `TN→TN`, `FP→FP`) hoặc 4 ô đảo nhãn:
   * **`FN → TP` (Mạng sửa đúng lỗi bỏ sót của BERT):** Mẫu độc hại thật bị `Ref` bỏ sót nhưng `Cand` phát hiện đúng (tăng TP).
   * **`TP → FN` (Mạng làm rơi mẫu đúng của BERT):** Mẫu độc hại thật được `Ref` bắt đúng nhưng bị `Cand` kéo trượt xuống dưới ngưỡng (giảm TP).
   * **`FP → TN` (Mạng gỡ báo động giả):** Mẫu sạch bị `Ref` gán nhầm độc hại nhưng `Cand` sửa về `0` (giảm FP).
   * **`TN → FP` (Mạng tạo báo động giả mới):** Mẫu sạch được `Ref` phân loại đúng nhưng bị `Cand` đẩy nhầm thành độc hại (tăng FP).
2. **Hiệu số lợi ích ròng (Net Trade-off):**
   $$
   \Delta\text{TP} = |\text{FN}\to\text{TP}| - |\text{TP}\to\text{FN}|, \qquad \Delta\text{FP} = |\text{TN}\to\text{FP}| - |\text{FP}\to\text{TN}|
   $$
   Trong đó $\Delta\text{TP} > 0$ giúp cải thiện **Recall**, còn $\Delta\text{FP} < 0$ giúp giảm báo động giả và cải thiện **Precision**.
3. **Kiểm toán khớp 100% Confusion Matrix:** Mọi hàng trong bảng Transition Matrix đều đã vượt qua kiểm tra `assert` toán học (tổng 8 ô bằng $5{,}307$; từng giá trị `TN, FP, FN, TP` và `F1` của cả `Ref` và `Cand` khớp tuyệt đối $0$ sai số với [`artifacts_gd1_gd2/master_results_summary.csv`](../artifacts_gd1_gd2/master_results_summary.csv)). Dữ liệu chi tiết lưu tại [`artifacts_gd3_l03/l03_error_analysis_audit.json`](../artifacts_gd3_l03/l03_error_analysis_audit.json).

---

## 2. Transition Matrix 4 chiều & Đánh đổi Lợi ích Ròng ($\Delta\text{TP}$ vs $\Delta\text{FP}$)

Nguồn dữ liệu chi tiết: [`artifacts_gd3_l03/l03_transition_matrix_summary.csv`](../artifacts_gd3_l03/l03_transition_matrix_summary.csv)

| Cặp so sánh (`Cand` vs `Ref`) | Ngưỡng | `FN→TP` | `TP→FN` | $\Delta\text{TP}$ | `FP→TN` | `TN→FP` | $\Delta\text{FP}$ | Tổng đảo | $\Delta\text{P}$ | $\Delta\text{R}$ | $\Delta\text{F1}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **F2: Late Fusion ($\alpha=0.05$)** vs BERT | $T=0.50$ | 1 | 0 | **+1** | 5 | 3 | **-2** | 9 (0.17%) | +0.0008 | +0.0011 | **+0.0010** |
| **F2: Late Fusion ($\alpha=0.05$)** vs BERT | $T^*=0.55$ | 0 | 1 | -1 | 13 | 0 | **-13** | 14 (0.26%) | +0.0030 | -0.0011 | **+0.0018** |
| **F1: Block-L2 Early ($\lambda=0.25$)** vs BERT | $T=0.50$ | 14 | 28 | -14 | 71 | 44 | **-27** | 157 (2.96%) | +0.0001 | -0.0156 | -0.0039 |
| **F1: Block-L2 Early ($\lambda=0.25$)** vs BERT | $T^*=0.55$ | 11 | 25 | -14 | 71 | 34 | **-37** | 141 (2.66%) | +0.0034 | -0.0156 | -0.0026 |
| **F0: Raw Concat** vs BERT | $T=0.50$ | 5 | 25 | -20 | 83 | 42 | **-41** | 155 (2.92%) | +0.0007 | -0.0222 | -0.0052 |
| **F0: Raw Concat** vs BERT | $T^*=0.55$ | 12 | 23 | -11 | 60 | 32 | **-28** | 127 (2.39%) | +0.0024 | -0.0122 | -0.0022 |
| **LGBM Combined** vs LGBM BERT | $T=0.50$ | 34 | 61 | -27 | 107 | 78 | **-29** | 280 (5.28%) | -0.0018 | -0.0300 | -0.0221 |
| **LGBM Combined** vs LGBM BERT | $T^*=0.31/0.27$ | 32 | 81 | -49 | 298 | 106 | -192 | 517 (9.74%) | +0.0285 | -0.0544 | +0.0028 |
| **Ext B1: BERT+Parent** vs BERT | $T=0.50$ | 7 | 19 | -12 | 67 | 37 | **-30** | 130 (2.45%) | +0.0016 | -0.0133 | -0.0022 |
| **Ext B1: BERT+Parent** vs BERT | $T^*=0.53/0.55$ | 33 | 16 | **+17** | 35 | 69 | +34 | 153 (2.88%) | -0.0011 | **+0.0189** | +0.0050 |
| **Ext B2: BERT+Parent+Net** vs BERT | $T=0.50$ | 14 | 36 | -22 | 98 | 62 | **-36** | 210 (3.96%) | -0.0013 | -0.0244 | -0.0074 |
| **Ext B2: BERT+Parent+Net** vs BERT | $T^*=0.57/0.55$ | 8 | 51 | -43 | 125 | 23 | -102 | 207 (3.90%) | +0.0078 | -0.0478 | -0.0106 |

![Biểu đồ phân rã Error Analysis 4 chiều và đánh đổi lợi ích ròng Delta TP vs Delta FP](../figures/l03_4way_transition_comparison.png)

### Nhận xét định lượng từ Transition Matrix:
1. **Quy luật đánh đổi nhất quán trên mọi cơ chế Fusion:** Khi đưa 15 đặc trưng mạng vào mô hình tuyến tính (`F0`, `F1`) hoặc cộng thêm vào mô hình cây (`LGBM Combined`), **lợi ích ròng chủ yếu nằm ở việc giảm báo động giả** ($\Delta\text{FP} = -27$ đến $-41$ tại $T=0.50$, giúp tăng nhẹ Precision), nhưng phải đánh đổi bằng việc **làm rơi nhiều mẫu độc hại đúng hơn số mẫu cứu được** ($\Delta\text{TP} = -14$ ở `Block-L2`, $-20$ ở `Raw Concat`, $-27$ ở `LightGBM`), kéo Recall giảm $-0.0156$ đến $-0.0300$ và khiến `F1` giảm nhẹ (không có ý nghĩa thống kê theo `HI03`).
2. **Định lượng lại đóng góp của nhánh Parent Text vs 15 đặc trưng mạng (`Ext B1` vs `Ext B2`):** Khi thêm ngữ cảnh văn bản cha (`Ext B1`) tại $T^*=0.53$, mô hình cứu thêm được `33` ca `FN→TP` so với `16` ca `TP→FN` ($\Delta\text{TP} = +17$, `F1` tăng $+0.0050$). Nhưng ngay khi nhét thêm 15 đặc trưng mạng vào (`Ext B2`), `TP→FN` vọt lên `51` ca so với chỉ `8` ca `FN→TP` ($\Delta\text{TP} = -43$), xác nhận trực tiếp rằng chính 15 đặc trưng cấu trúc mạng tạo ra hiệu ứng cắt giảm dự đoán dương tính hàng loạt.

---

## 3. Giải mã Hiện tượng "Biên Hẹp" của `Late Fusion (α = 0.05)`

Nguồn dữ liệu đầy đủ 100% mẫu đảo nhãn: [`artifacts_gd3_l03/l03_all_flips_late_fusion.csv`](../artifacts_gd3_l03/l03_all_flips_late_fusion.csv)

Trong GĐ2, `Late Fusion (α = 0.05)` là phương pháp tuyến tính duy nhất cho `F1@0.50` (`0.4448` vs `0.4438`) và `F1@0.55` (`0.4392` vs `0.4374`) cao hơn `BERT-only`. Tuy nhiên, Error Analysis 4 chiều phơi bày bản chất cực kỳ mong manh của mức tăng này:

* **Tại ngưỡng $T = 0.50$ (chỉ 9/5,307 mẫu thay đổi — $0.17\%$ tập Test):**
  * **1 ca `FN → TP` duy nhất:** `cad_22708` (`conv=618`, `r/smuggies`, `PersonDirectedAbuse`), trong đó `p_BERT = 0.4998`, `p_Net = 0.5359` → `p_Late = 0.5016` ($\Delta p = +0.0018$).
  * **0 ca `TP → FN`**.
  * **5 ca `FP → TN`:** `cad_9491` (`0.5051→0.4962`), `cad_26300` (`0.5007→0.4919`), `cad_26450` (`0.5044→0.4972`), `cad_12305` (`0.5011→0.4970`), `cad_26831` (`0.5001→0.4984`). Cả 5 đều có `p_BERT ∈ [0.5001, 0.5051]` sát biên và xác suất mạng thấp (`0.32–0.47`).
  * **3 ca `TN → FP`:** `cad_1148` (`0.4980→0.5002`), `cad_5828` (`0.4998→0.5017`), `cad_13094` (`0.4989→0.5005`).
* **Tại ngưỡng $T^* = 0.55$ (chỉ 14/5,307 mẫu thay đổi — $0.26\%$ tập Test):**
  * **0 ca `FN → TP`**, **1 ca `TP → FN`** (`cad_24533`, `conv=1115`, `p_BERT = 0.5507 → p_Late = 0.5472`), **13 ca `FP → TN`** (với `p_BERT ∈ [0.5502, 0.5625]`) và **0 ca `TN → FP`**.
* **Kết nối trực tiếp với kiểm định `HI03`:** Vì $\alpha = 0.05$ chỉ dịch chuyển xác suất trung bình `0.0108` trên toàn tập Test (và tối đa `0.0126` tại các mẫu đảo nhãn quanh ngưỡng), `Late Fusion` **chỉ tác động lên một dải ranh giới hẹp sát ngưỡng cắt**. Do số ca sửa ở lớp đa số (`13 FP→TN`) áp đảo so với `1 TP→FN`, McNemar's Test (đo Accuracy) trả $p_{\text{exact}} = 0.0018$, nhưng trên mục tiêu thực chất là phát hiện lớp độc hại thì mức nhích `F1` (`+0.0010` tại $0.50$, `+0.0018` tại $0.55$) hoàn toàn không đạt ý nghĩa thống kê (Paired Bootstrap $p = 0.2418$ và $p = 0.0579 \ge 0.05$).

---

## 4. Phân tích Định tính 12 Ví dụ Hội thoại Thực tế (`Block-L2 Early Fusion` vs `BERT-only` @ `T=0.50`)

Để quan sát cơ chế vận hành thực chất ở cấp độ đặc trưng (`Feature-level Fusion`), nhóm chọn **`Block-L2 Early Fusion (λ = 0.25)`** tại $T = 0.50$ (`157` ca đảo nhãn, `Val PR-AUC = 0.4586` cao nhất nhóm Fusion tuyến tính) và kiểm chứng trực tiếp **12 mẫu tiêu biểu** (`3` mẫu × `4` nhóm) từ [`artifacts_gd3_l03/l03_curated_12_examples_early_l2.csv`](../artifacts_gd3_l03/l03_curated_12_examples_early_l2.csv).

### 4.1. Nhóm 1: `FN → TP` — Mạng sửa đúng lỗi bỏ sót của BERT (`14` mẫu)

| `utt_id` (`conv`) | Subreddit & Nhãn CAD | `p_BERT` → `p_Early` ($\Delta p$) | Chỉ số mạng | Trích dẫn văn bản & Ngữ cảnh cha |
| :--- | :--- | :---: | :--- | :--- |
| **`cad_24555`** (`conv=1123`) | `r/conspiracy` \| `IdentityDirectedAbuse` (mental disabilities) | `0.4521` → `0.5040` (`+0.0519`) | `root=0`, `d=4`, `in=2, out=3`, `recip=1`, `nU=77` | *"Who said I believe in Q? ... You only show up with your fucktard anti-Q username in Q posts to shit on people..."* (trả lời bình luận công kích qua lại) |
| **`cad_22708`** (`conv=618`) | `r/smuggies` \| `PersonDirectedAbuse` | `0.4998` → `0.5373` (`+0.0375`) | `root=0`, `d=2`, `in=0, out=1`, `nU=42, nS=31` | *"Kaepernick got so worked up... Just kidding he's a virtue signaling phony who has never voted in his life."* (mỉa mai, cũng là ca `FN→TP` của Late Fusion) |
| **`cad_22784`** (`conv=665`) | `r/4chan` \| `PersonDirectedAbuse` | `0.4798` → `0.5020` (`+0.0222`) | `root=0`, `d=3`, `in=1, out=1`, `nU=20, nS=18` | *"\*super reatard"* (lách chính tả, trả lời câu cha *"Its jojo you retard"*) |

**Phân tích:** Cả 3 ca đều nằm sâu trong chuỗi trả lời (`depth = 2–4`, `root = 0`) của các luồng tranh cãi trung bình–lớn (`nU = 20–77`). Khi câu chứa mỉa mai (`cad_22708`), viết sai chính tả lách từ (`cad_22784`) hoặc công kích lẫn trong lập luận dài (`cad_24555`) khiến `BERT` chấm cận dưới ngưỡng (`0.45–0.50`), tín hiệu mạng ở tầng sâu giúp đẩy vượt ngưỡng `0.50`.

### 4.2. Nhóm 2: `TP → FN` — Mạng làm rơi mẫu đúng của BERT (`28` mẫu)

| `utt_id` (`conv`) | Subreddit & Nhãn CAD | `p_BERT` → `p_Early` ($\Delta p$) | Chỉ số mạng | Trích dẫn văn bản |
| :--- | :--- | :---: | :--- | :--- |
| **`cad_20644`** (`conv=815`) | `r/subredditcancer` \| `PersonDirectedAbuse` | `0.6060` → `0.4884` (`-0.1176`) | **`root=1, d=0`**, `in=2, out=0`, `nU=4, dom=0.500` | *"U/LibraryLass posts constantly about users... She is a self righteos cunt... FUCK YOU! CUNT!"* |
| **`cad_27432`** (`conv=1082`) | `r/CCJ2` \| `IdentityDirectedAbuse` (gay men) | `0.5197` → `0.4289` (`-0.0907`) | **`root=1, d=0`**, `in=9, out=5`, `nU=21, dom=0.286` | *"Please respect our China okay? ... Thought you fags would have a good laugh at it."* |
| **`cad_20605`** (`conv=195`) | `r/conspiracy` \| `IdentityDirectedAbuse` (mental disabilities) | `0.5742` → `0.4237` (`-0.1504`) | **`root=1, d=0`**, `in=2, out=2`, `nU=6, dom=0.667` | *"If you find yourself agreeing with the extreme the odds are you're a loony..."* |

**Phân tích:** Đây là **điểm yếu nghiêm trọng nhất** của phép kết hợp đặc trưng mạng: `cad_20644` chứa chửi thề công kích cá nhân cực nặng (`BERT = 0.6060`), `cad_27432` chứa từ miệt thị nhóm tính dục (`fags`), nhưng vì đều là **bài đăng gốc (`is_root_comment = 1, depth = 0`) trong hội thoại quy mô nhỏ (`nU = 4–21`, `dominance` cao)** nên nhánh mạng chấm rất thấp (`p_Net = 0.29–0.41`), kéo tụt xác suất kết hợp `-0.09` đến `-0.15` xuống dưới `0.50`.

### 4.3. Nhóm 3: `FP → TN` — Mạng giúp gỡ báo động giả của BERT (`71` mẫu)

| `utt_id` (`conv`) | Subreddit & Nhãn CAD | `p_BERT` → `p_Early` ($\Delta p$) | Chỉ số mạng | Trích dẫn văn bản |
| :--- | :--- | :---: | :--- | :--- |
| **`cad_26558`** (`conv=564`) | `r/conspiracy` \| `Neutral` | `0.5689` → `0.4462` (`-0.1227`) | **`root=1, d=0`**, `nU=3, nS=2, dom=0.667` | *"Alex Jones on Trial \| What's Wrong with Zionism?"* |
| **`cad_26910`** (`conv=968`) | `r/conspiracy` \| `Neutral` | `0.5202` → `0.3877` (`-0.1325`) | **`root=1, d=0`**, `nU=3, nS=2, dom=0.667` | *"BUSH-AZNAR Memo: When the Iraq War is actually about anti-semitism"* |
| **`cad_260`** (`conv=364`) | `r/conspiracy` \| `Neutral` | `0.6162` → `0.4919` (`-0.1243`) | **`root=1, d=0`**, `nU=8, nS=5, dom=0.375` | Bài phân tích dài về Freemasonry chứa các từ *"Lucifer"*, *"occult"*, *"corrupt"* |

**Phân tích:** `BERT` có xu hướng nhạy cảm quá mức (false positive) với các bài đăng chứa từ khóa nhạy cảm về chính trị, tôn giáo hoặc thuyết âm mưu (`Zionism`, `anti-semitism`, `Lucifer`). Nhánh mạng tạo lực kéo âm mạnh (`-0.12` đến `-0.13`) tại các bài gốc ít bình luận, vô tình khớp với nhiều tiêu đề bài đăng trung tính trên `r/conspiracy` và gỡ được `71` báo động giả.

### 4.4. Nhóm 4: `TN → FP` — Mạng tạo báo động giả mới (`44` mẫu)

| `utt_id` (`conv`) | Subreddit & Nhãn CAD | `p_BERT` → `p_Early` ($\Delta p$) | Chỉ số mạng | Trích dẫn văn bản & Ngữ cảnh cha |
| :--- | :--- | :---: | :--- | :--- |
| **`cad_10736`** (`conv=735`) | `r/conspiracy` \| `Neutral` | `0.4305` → `0.5047` (`+0.0742`) | `root=0, d=4, recip=1, nU=44, nS=26` | *"Because if Matthew is simply killing to kill... he's not a terrorist..."* (tranh luận lý lẽ sâu với câu cha về định nghĩa khủng bố) |
| **`cad_16059`** (`conv=1071`) | `r/conspiracy` \| `Neutral` | `0.4653` → `0.5254` (`+0.0600`) | `root=0, d=4, in=4, out=6, recip=1, nU=83` | *"I think you did not understand my question. Let me repeat: What exactly do you think happened here?"* (hỏi vặn lại trong thread đông) |
| **`cad_7324`** (`conv=529`) | `r/smuggies` \| `Neutral` | `0.4909` → `0.5441` (`+0.0533`) | `root=0, d=1, in=3, out=2, nU=43, nS=38` | *"Imagining a cat saying Yikes like some annoying redditor is hilarious. Good meme."* (đùa cợt vô hại trong thread đông người) |

**Phân tích:** Cả 3 ca đều là bình luận trung tính hoàn toàn hợp lệ (`BERT` đoán đúng `< 0.50`). Tuy nhiên, vì xuất hiện ở các nhánh phản hồi sâu hoặc hội thoại đông người (`nU = 43–83`), tín hiệu mạng đẩy xác suất tăng `+0.053` đến `+0.074`, biến tranh luận lành mạnh hoặc bình luận meme thành báo động giả mới (`44` ca, gấp hơn `3` lần số ca `14 FN→TP` cứu được!).

---

## 5. Phân tích Nguyên nhân Gốc rễ (Root Cause Analysis)

Nguồn số liệu hồ sơ mạng: [`artifacts_gd3_l03/l03_quadrant_network_profile.csv`](../artifacts_gd3_l03/l03_quadrant_network_profile.csv)

| Nhóm chuyển đổi (`Block-L2 @ T=0.50`) | Số mẫu | `p_BERT` TB | `p_Net` TB | $\Delta p$ TB | `% Root` (`root=1`) | Độ sâu TB (`depth`) | Quy mô TB (`nU`) | Số người TB (`nS`) | Dominance TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FN → TP` (Sửa lỗi BERT)** | 14 | 0.4814 | 0.5019 | **+0.0277** | **0.0%** | **2.64** | **73.1** | **44.7** | **0.050** |
| **`TN → FP` (Tạo báo động giả)** | 44 | 0.4842 | 0.5214 | **+0.0308** | **0.0%** | **2.48** | **58.2** | **38.0** | **0.050** |
| **`FP → TN` (Gỡ báo động giả)** | 71 | 0.5339 | 0.4073 | **-0.0746** | **50.7%** | **0.76** | **25.5** | **20.2** | **0.269** |
| **`TP → FN` (Làm rơi mẫu đúng)** | 28 | 0.5416 | 0.4019 | **-0.0754** | **35.7%** | **0.79** | **17.6** | **14.1** | **0.303** |

![Biểu đồ cơ chế thiên lệch cấu trúc mạng và vùng đảo nhãn Block-L2 Early Fusion](../figures/l03_quadrant_structural_bias.png)

Bảng tổng hợp và Hình trên giải mã hoàn toàn cơ chế vận hành thực sự của 15 đặc trưng mạng khi ghép vào `BERT`:

1. **Cơ chế "Root/Small-Thread Downweight vs. Deep/Crowded-Thread Upweight":**
   * Mọi mẫu có `FN→TP` ($14$ ca) và `TN→FP` ($44$ ca) đều có **`0.0%` là Root Comment**, độ sâu phản hồi trung bình cao (`2.48–2.64`), nằm trong luồng đông người (`nU = 58–73`, `dominance = 0.05`), và đều nhận độ đẩy xác suất dương gần như đồng nhất ($\Delta p \approx +0.028$ đến $+0.031$).
   * Ngược lại, các nhóm bị kéo giảm xác suất (`FP→TN` và `TP→FN`) tập trung mạnh ở **bài đăng gốc (`35.7%–50.7%` là Root)**, độ sâu nông (`0.76–0.79`), quy mô luồng nhỏ (`nU = 17.6–25.5`), tỷ lệ chi phối cá nhân cao (`dominance = 0.27–0.30`), và chịu lực kéo âm cực mạnh ($\Delta p \approx -0.075$).
2. **Tại sao đặc trưng mạng không phân tách được *Tranh cãi độc hại* với *Thảo luận lành mạnh đông người*?**
   * So sánh trực tiếp hai hàng đầu bảng (`FN→TP` vs `TN→FP`): cả hai gần như **giống hệt nhau về hình học đồ thị** (`0% Root`, `depth ≈ 2.5`, `dominance ≈ 0.050`, `nU ≈ 58–73`, `in_degree ≈ 1.0–1.8`, `out_degree ≈ 1.8–2.4`). Do đặc trưng mạng thuần túy không đọc được *thái độ/cảm xúc của các cạnh phản hồi* (tranh luận khoa học lịch sự vs chửi bới tập thể đều tạo đồ thị sâu và đông tương tự), lực đẩy `+0.03` quét lên cả 2 nhóm: cứu được `14` ca `FN→TP` nhưng kéo theo `44` ca `TN→FP`.
   * Tương tự ở chiều kéo giảm (`FP→TN` vs `TP→FN`): bài gốc thread nhỏ vừa có tiêu đề báo chí/thuyết âm mưu vô hại (`cad_26558`), vừa có bài đăng chửi bới trực diện (`cad_20644`). Do hệ số hồi quy phạt nặng vị trí `root` và `dominance` cao, mô hình gỡ được `71` `FP` nhưng làm rớt `28` `TP` thật — khiến **tác dụng tổng hợp trên `F1` và `PR-AUC` không thể vượt `BERT-only` một cách có ý nghĩa thống kê**.

---

## 6. Bàn giao cho Hùng (`H05` Demo) & Lâm (`L04` Thảo luận)

### 6.1. Danh sách `conversation_id` tiêu biểu bàn giao làm Demo (`H05`)

Nguồn đầy đủ: [`artifacts_gd3_l03/l03_demo_conversations_handoff.csv`](../artifacts_gd3_l03/l03_demo_conversations_handoff.csv)

| `conversation_id` | Subreddit | Số bình luận (`nU`) | Số Toxic (`%`) | Max Depth | Vai trò trình diễn trong Demo (`H05`) |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`3`** | `r/conspiracy` | 12 | 3 (25.00%) | 2 | Hội thoại tham chiếu RQ2 (`SNA Experiment Guide`): luồng thảo luận lành mạnh bị Network-only gắn cờ nhầm. |
| **`4`** | `r/TumblrInAction` | 33 | 5 (15.15%) | 3 | Hội thoại tham chiếu RQ2 (`SNA Experiment Guide`): cụm tương tác nóng có nhiều bình luận độc hại. |
| **`1123`** | `r/conspiracy` | 77 | 2 (2.60%) | 6 | Minh họa **`FN → TP`**: chứa `cad_24555` (`depth=4, recip=1`), nhánh mạng cứu lỗi bỏ sót của BERT. |
| **`618`** | `r/smuggies` | 42 | 8 (19.05%) | 5 | Minh họa **`FN → TP` (cả Late & Early Fusion)**: chứa `cad_22708`, ca sửa lỗi duy nhất của Late Fusion @ `0.50`. |
| **`815`** | `r/subredditcancer` | 4 | 2 (50.00%) | 1 | Minh họa **`TP → FN`**: chứa `cad_20644` (`root=1`), chửi bới nặng nhưng thread nhỏ bị nhánh mạng kéo tụt. |
| **`564`** | `r/conspiracy` | 3 | 1 (33.33%) | 1 | Minh họa **`FP → TN`**: chứa `cad_26558` (`root=1`), tiêu đề trung tính nhạy cảm được nhánh mạng gỡ báo động giả. |
| **`735`** | `r/conspiracy` | 44 | 8 (18.18%) | 6 | Minh họa **`TN → FP`**: chứa `cad_10736` (`depth=4`), tranh luận lý lẽ sâu bị đẩy nhầm thành độc hại. |
| **`1071`** | `r/conspiracy` | 83 | 13 (15.66%) | 6 | Minh họa **`TN → FP`**: chứa `cad_16059` (`depth=4, nU=83`), hỏi vặn quan điểm trong thread đông người. |

### 6.2. Kết luận khoa học chuyển giao cho `L04` (Discussion / RQ3 / Limitations)

1. **Giải thích cơ chế cho RQ3 & H3:** Kết hợp `BERT + 15 Network` không tạo ra cải thiện có ý nghĩa thống kê trên toàn cục không phải do thiếu dữ liệu hay lỗi cài đặt, mà vì **15 đặc trưng mạng tĩnh học một quy luật thiên lệch cấu trúc đơn giản** (*phạt bài gốc/thread nhỏ* và *đẩy điểm bài phản hồi sâu/thread đông*). Quy luật này làm Precision nhích nhẹ nhờ gỡ `FP` ở các bài gốc chứa từ khóa nhạy cảm, nhưng đánh mất lượng `TP` đáng kể ở các bài đăng gốc độc hại và phát sinh thêm `FP` ở các cuộc tranh luận lành mạnh đông người.
2. **Định hướng Future Work trực tiếp từ Error Analysis:** Để giải quyết đúng điểm mù đã chỉ ra ở `cad_22784` (`*super reatard` trả lời `"Its jojo you retard"`) và `cad_10736` (tranh luận sâu không độc hại), cần chuyển từ **đặc trưng đồ thị vô hướng cảm xúc (structural-only)** sang **mô hình hóa ngữ cảnh cạnh phản hồi có hướng ngữ nghĩa (Text-on-Graph / GNN lan truyền trạng thái độc hại từ `parent_text` sang bình luận con)**.
