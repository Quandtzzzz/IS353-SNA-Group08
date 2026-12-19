# BÁO CÁO GIAI ĐOẠN 3 (H04): ABLATION STUDY 5 NHÓM ĐẶC TRƯNG MẠNG (RQ4) & BỘ BIỂU ĐỒ TRỰC QUAN HÓA 300 DPI

* **Đề tài:** B.9 – Detecting Toxic Conversations Using Network and Language Signals
* **Môn học:** IS353.R11 – Phân tích mạng xã hội (SNA)
* **Nhóm thực hiện:** Nhóm 08 | **Phụ trách hạng mục H04:** Lê Thanh Hùng
* **Tập dữ liệu đánh giá:** CAD (Contextual Abuse Dataset) — Train $N = 13,582$ (Độc hại: $2,399$), Validation $N = 4,525$ (Độc hại: $795$), Test $N = 5,307$ (Độc hại: $900$); Nhánh hội thoại sâu (`depth >= 3`) trên Test $N = 1,542$ (Độc hại: $256$).

---

## Tóm tắt kết quả chính (Trả lời trực tiếp RQ4)

> **Câu hỏi nghiên cứu RQ4:** *Trong 15 đặc trưng mạng thuộc 5 nhóm cấu trúc đồ thị tương tác, nhóm đặc trưng nào mang lại tín hiệu hữu ích nhất và nhóm nào gây nhiễu khi dự đoán độc hại?*

1. **Khi xét độc lập (`Network-only`):** Hiệu năng tổng thể của 15 đặc trưng mạng rất thấp ($\text{Test PR-AUC} = 0.1666$, thấp hơn tỷ lệ nền $0.1696$). Nhóm **5. Quy mô & Chi phối (`Conv Scale`)** đóng góp lớn nhất ($\Delta \text{PR-AUC} = -0.0033$ khi loại bỏ), theo sau là **1. Bậc tương tác (`Degree`)** và **2. Tầm ảnh hưởng (`PageRank`)** (cùng $-0.0013$). Ngược lại, **4. Cấu trúc cây phản hồi (`Reply Tree`)** ($+0.0003$) và **3. Tương tác cặp đôi (`Dyadic`)** ($+0.0002$) hơi gây nhiễu khi đứng một mình.
2. **Khi kết hợp thuần túy với văn bản (`Early Fusion Block-L2`, $\lambda = 0.25$):** Loại bỏ từng nhóm đơn lẻ cho thấy **1. Bậc tương tác (`Degree`)** có đóng góp dương rõ nhất ($\Delta \text{PR-AUC} = -0.0013$, $\Delta \text{F1}@T^* = -0.0055$), còn **2. Tầm ảnh hưởng (`PageRank`)** gây nhiễu nhẹ ($+0.0002$). Tuy nhiên, khi loại bỏ **toàn bộ 15 đặc trưng mạng** (quay về `BERT-only`), hiệu năng Test tăng lên $0.4319$ ($\Delta \text{PR-AUC} = +0.0013$), khẳng định 15 đặc trưng tô-pô tĩnh chưa đủ mạnh để vượt tín hiệu ngôn ngữ khi thiếu ngữ cảnh bình luận cha.
3. **Khi có ngữ cảnh bình luận cha (`Ext B2: BERT + Parent Context + 15 Net + Meta`):** **Cả 5/5 nhóm đặc trưng mạng đều đóng góp dương vào $\text{PR-AUC}$** trên cả toàn tập Test ($\text{Full} = 0.4357$) lẫn nhánh hội thoại sâu (`depth >= 3`, $\text{Full} = 0.4709$). Trong đó, **1. Bậc tương tác (`Degree`)** là nhóm hữu ích nhất ở cả toàn tập ($\Delta \text{PR-AUC} = -0.0046$) và đặc biệt nổi bật ở nhánh sâu ($\Delta \text{PR-AUC} = -0.0084$). Ngược lại, xét riêng tại ngưỡng cứng $T^*$, việc bỏ từng nhóm mạng giúp $\text{F1}@T^*$ cải thiện nhẹ do ngưỡng $T^*$ dịch chuyển từ $0.57$ về $0.55$ (và $0.53$ ở `Ext B1`), cho thấy vai trò chính của 15 đặc trưng mạng trong `Ext B2` là **cải thiện khả năng xếp hạng xác suất ($\text{PR-AUC}$)** hơn là tối ưu điểm cắt cứng.

---

## 1. Thiết lập thực nghiệm Ablation Study

### 1.1 Phân nhóm 15 đặc trưng mạng tương tác

Toàn bộ 15 đặc trưng đồ thị trích xuất độc lập trên từng phân tập (chống rò rỉ đồ thị) được chia thành 5 nhóm chức năng:

| STT | Nhóm đặc trưng mạng | Số chiều | Danh sách đặc trưng thành phần |
| :---: | :--- | :---: | :--- |
| 1 | **1. Bậc tương tác (`Degree`)** | 5 | `speaker_out_degree_w`, `speaker_in_degree_w`, `speaker_out_degree_unw`, `speaker_in_degree_unw`, `speaker_degree_ratio` |
| 2 | **2. Tầm ảnh hưởng (`PageRank`)** | 1 | `speaker_pagerank` |
| 3 | **3. Tương tác cặp đôi (`Dyadic`)** | 3 | `pair_reply_count`, `is_reciprocal`, `dyadic_intensity` |
| 4 | **4. Cấu trúc cây phản hồi (`Reply Tree`)** | 3 | `is_root_comment`, `reply_tree_depth`, `is_self_reply` |
| 5 | **5. Quy mô & Chi phối (`Conv Scale`)** | 3 | `conv_total_utterances`, `conv_total_speakers`, `speaker_dominance` |

### 1.2 Giao thức đánh giá công bằng & Chiến lược loại trừ

* **Chiến lược Leave-One-Network-Group-Out:** Với mỗi nhánh mô hình, lần lượt loại bỏ hoàn toàn 1 trong 5 nhóm đặc trưng mạng, huấn luyện lại mô hình và tính độ chênh lệch $\Delta = \text{Metric}_{\text{w/o Group}} - \text{Metric}_{\text{Full}}$.
  * $\Delta < 0$: Loại bỏ nhóm làm **giảm** hiệu năng $\Rightarrow$ Nhóm mang tín hiệu **hữu ích**.
  * $\Delta > 0$: Loại bỏ nhóm làm **tăng** hiệu năng $\Rightarrow$ Nhóm **gây nhiễu**.
* **Giao thức công bằng (`HI01`):** Sử dụng thống nhất bộ phân lớp `LogisticRegression` (`class_weight='balanced'`, `solver='lbfgs'`, `max_iter=2000`, `random_state=42`), lưới điều chuẩn $C \in \{0.01, 0.1, 0.5, 1.0, 5.0\}$ chọn $C^*$ theo `Val PR-AUC`, và quét ngưỡng $T^* \in [0.10, 0.90]$ (bước $0.01$) duy nhất trên tập Validation.
* **3 nhánh thực nghiệm:** (1) `Network-only`, (2) `Early Fusion Block-L2` ($\lambda_{\text{net}} = 0.25$), và (3) `Ext B2 (Full)` gồm `[L2(BERT_child), 0.10·L2(BERT_parent), 0.25·L2(Net), 0.10·StandardScaler([has_parent, cosine_sim])]`.

---

## 2. Kết quả Ablation Study 5 nhóm đặc trưng mạng

### 2.1 Nhánh 1: `Network-only` (Baseline 3 — 15 đặc trưng mạng)

| Cấu hình (Nhóm bị loại bỏ) | Số Net | $C^*$ | Val PR-AUC | Test PR-AUC | \$\\Delta\$PR-AUC | F1@0.50 | \$\\Delta\$F1@0.50 | Val $T^*$ | F1@$T^*$ | \$\\Delta\$F1@$T^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **None (Full — 15 Net)** | **15** | **5.0** | **0.1936** | **0.1666** | **0.0000** | **0.2678** | **0.0000** | **0.36** | **0.2850** | **0.0000** |
| w/o 1. Bậc tương tác (`Degree [5]`) | 10 | 1.0 | 0.1918 | 0.1653 | $-0.0013$ | 0.2640 | $-0.0038$ | 0.43 | 0.2806 | $-0.0044$ |
| w/o 2. Tầm ảnh hưởng (`PageRank [1]`) | 14 | 0.1 | 0.1921 | 0.1653 | $-0.0013$ | 0.2654 | $-0.0024$ | 0.35 | 0.2869 | $+0.0019$ |
| w/o 3. Tương tác cặp đôi (`Dyadic [3]`) | 12 | 5.0 | 0.1924 | 0.1668 | $+0.0002$ | 0.2672 | $-0.0006$ | 0.41 | 0.2841 | $-0.0009$ |
| w/o 4. Cây phản hồi (`Reply Tree [3]`) | 12 | 5.0 | 0.1855 | 0.1669 | $+0.0003$ | 0.2645 | $-0.0033$ | 0.37 | 0.2843 | $-0.0007$ |
| w/o 5. Quy mô & Chi phối (`Conv Scale [3]`) | 12 | 5.0 | 0.1908 | 0.1633 | **$-0.0033$** | 0.2690 | $+0.0012$ | 0.36 | 0.2847 | $-0.0003$ |

**Nhận xét:**

* Trong mô hình thuần mạng, **5. Quy mô & Chi phối (`Conv Scale`)** là nhóm giữ vai trò quan trọng nhất về mặt xếp hạng xác suất ($\Delta \text{PR-AUC} = -0.0033$), tiếp theo là **1. Bậc tương tác (`Degree`)** và **2. Tầm ảnh hưởng (`PageRank`)** (cùng $-0.0013$).
* **4. Cây phản hồi (`Reply Tree`)** và **3. Tương tác cặp đôi (`Dyadic`)** có $\Delta \text{PR-AUC}$ dương nhẹ ($+0.0003$ và $+0.0002$), cho thấy khi thiếu nội dung văn bản, độ sâu hay tương tác hai chiều đơn thuần không đủ phân biệt bình luận độc hại với tranh luận sôi nổi bình thường.

---

| Cấu hình (Nhóm bị loại bỏ) | Số Net | $C^*$ | Val PR-AUC | Test PR-AUC | \$\\Delta\$PR-AUC | F1@0.50 | \$\\Delta\$F1@0.50 | Val $T^*$ | F1@$T^*$ | \$\\Delta\$F1@$T^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **None (Full — 15 Net)** | **15** | **0.5** | **0.4586** | **0.4306** | **0.0000** | **0.4399** | **0.0000** | **0.55** | **0.4348** | **0.0000** |
| w/o 1. Bậc tương tác (`Degree [5]`) | 10 | 0.5 | 0.4588 | 0.4293 | **$-0.0013$** | 0.4401 | $+0.0002$ | 0.55 | 0.4293 | **$-0.0055$** |
| w/o 2. Tầm ảnh hưởng (`PageRank [1]`) | 14 | 0.5 | 0.4583 | 0.4308 | $+0.0002$ | 0.4355 | $-0.0044$ | 0.55 | 0.4344 | $-0.0004$ |
| w/o 3. Tương tác cặp đôi (`Dyadic [3]`) | 12 | 0.5 | 0.4565 | 0.4303 | $-0.0003$ | 0.4390 | $-0.0009$ | 0.55 | 0.4351 | $+0.0003$ |
| w/o 4. Cây phản hồi (`Reply Tree [3]`) | 12 | 0.5 | 0.4572 | 0.4297 | $-0.0009$ | 0.4372 | $-0.0027$ | 0.55 | 0.4327 | $-0.0021$ |
| w/o 5. Quy mô & Chi phối (`Conv Scale [3]`) | 12 | 0.5 | 0.4585 | 0.4300 | $-0.0006$ | 0.4362 | $-0.0037$ | 0.55 | 0.4341 | $-0.0007$ |
| *Đối chiếu: All 15 Net (`BERT-only`)* | *0* | *0.5* | *0.4524* | *0.4319* | *$+0.0013$* | *0.4438* | *$+0.0039$* | *0.55* | *0.4374* | *$+0.0026$* |

**Nhận xét:**

* Trong không gian kết hợp `BERT + Net (Block-L2)`, **1. Bậc tương tác (`Degree`)** là nhóm duy nhất tạo sụt giảm rõ rệt trên cả $\text{PR-AUC}$ ($-0.0013$) lẫn $\text{F1}@T^*$ ($-0.0055$) khi bị loại bỏ, theo sau là **4. Cây phản hồi (`Reply Tree`)** ($-0.0009$).
* **2. Tầm ảnh hưởng (`PageRank`)** là nhóm duy nhất có $\Delta \text{PR-AUC} > 0$ ($+0.0002$), phản ánh độ trùng lặp thông tin cao với các đặc trưng bậc vào/ra trong `Degree`.
* Đáng chú ý, dù trên tập Validation `Full Early Fusion L2` ($0.4586$) cao hơn `BERT-only` ($0.4524$), nhưng trên tập Test việc bỏ toàn bộ 15 đặc trưng mạng vẫn giúp `BERT-only` nhỉnh hơn ($+0.0013$ PR-AUC và $+0.0026$ F1@$T^*$). Điều này cho thấy ghép trực tiếp đặc trưng tô-pô tĩnh mà không có ngữ cảnh bình luận cha dễ bị suy giảm tổng quát hóa nhẹ trên tập Test.

---

### 2.3 Nhánh 3: `Ext B2 (BERT + Parent Context + 15 Net + Meta)` — Toàn tập & Nhánh sâu (`depth >= 3`)

| Cấu hình (Nhóm bị loại bỏ) | Số Net | $C^*$ | Val PR-AUC | Test PR-AUC | \$\\Delta\$PR-AUC | Val $T^*$ | F1@$T^*$ | \$\\Delta\$F1@$T^*$ | Deep3 PR-AUC | \$\\Delta\$Deep3 PR-AUC | Deep3 F1@$T^*$ | \$\\Delta\$Deep3 F1@$T^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **None (Full — Ext B2)** | **15** | **1.0** | **0.4582** | **0.4357** | **0.0000** | **0.57** | **0.4268** | **0.0000** | **0.4709** | **0.0000** | **0.4277** | **0.0000** |
| w/o 1. Bậc tương tác (`Degree [5]`) | 10 | 0.5 | 0.4594 | 0.4311 | **$-0.0046$** | 0.55 | 0.4323 | $+0.0055$ | 0.4625 | **$-0.0084$** | 0.4315 | $+0.0038$ |
| w/o 2. Tầm ảnh hưởng (`PageRank [1]`) | 14 | 0.5 | 0.4594 | 0.4327 | $-0.0030$ | 0.55 | 0.4303 | $+0.0035$ | 0.4653 | $-0.0056$ | 0.4340 | $+0.0063$ |
| w/o 3. Tương tác cặp đôi (`Dyadic [3]`) | 12 | 0.5 | 0.4582 | 0.4320 | $-0.0037$ | 0.55 | 0.4357 | $+0.0089$ | 0.4641 | $-0.0068$ | 0.4389 | $+0.0112$ |
| w/o 4. Cây phản hồi (`Reply Tree [3]`) | 12 | 0.5 | 0.4596 | 0.4320 | $-0.0037$ | 0.55 | 0.4342 | $+0.0074$ | 0.4660 | $-0.0049$ | 0.4399 | $+0.0122$ |
| w/o 5. Quy mô & Chi phối (`Conv Scale [3]`) | 12 | 0.5 | 0.4600 | 0.4316 | $-0.0041$ | 0.55 | 0.4369 | $+0.0101$ | 0.4644 | $-0.0065$ | 0.4399 | $+0.0122$ |
| *Đối chiếu: All 15 Net (`Ext B1`)* | *0* | *0.5* | *0.4598* | *0.4341* | *$-0.0016$* | *0.53* | *0.4424* | *$+0.0156$* | *0.4633* | *$-0.0076$* | *0.4434* | *$+0.0157$* |

**Nhận xét:**

* **Hiệu ứng cộng hưởng rõ rệt về $\text{PR-AUC}$:** Khi kết hợp đầy đủ ngữ cảnh bình luận cha (`Parent BERT + Meta`) cùng 15 đặc trưng mạng, **toàn bộ 5/5 nhóm đặc trưng mạng đều mang lại đóng góp dương** (loại bất kỳ nhóm nào cũng làm giảm Test $\text{PR-AUC}$ từ $-0.0030$ đến $-0.0046$, và làm giảm $\text{Deep3 PR-AUC}$ từ $-0.0049$ đến $-0.0084$).
* **Nhóm mạnh nhất:** **1. Bậc tương tác (`Degree`)** tiếp tục dẫn đầu mức độ đóng góp ở cả toàn tập ($\Delta = -0.0046$) và nhánh sâu `depth >= 3` ($\Delta = -0.0084$), theo sau là **5. Quy mô & Chi phối (`Conv Scale`)** ($-0.0041$ toàn tập) và **3. Tương tác cặp đôi (`Dyadic`)** ($-0.0068$ nhánh sâu).
* **Sự đánh đổi giữa $\text{PR-AUC}$ và $\text{F1}@T^*$:** Do `Ext B2 Full` chọn $C^* = 1.0$ và ngưỡng tối ưu trên Validation bị đẩy cao lên $T^* = 0.57$, Recall tại ngưỡng này giảm làm $\text{F1}@T^*$ dừng ở $0.4268$ (so với $0.4424$ của `Ext B1` tại $T^* = 0.53$). Ngược lại, ở góc độ độ đo không phụ thuộc ngưỡng, `Ext B2 Full` vẫn là mô hình đạt **$\text{PR-AUC}$ cao nhất toàn hệ thống** ($0.4357$ toàn tập và $0.4709$ ở nhánh sâu).

---

### 2.4 Bảng tổng hợp xếp hạng đóng góp 5 nhóm đặc trưng mạng (RQ4)

| Nhánh mô hình | Nhóm hữu ích nhất ($\Delta\text{PR-AUC}$ âm lớn nhất) | Nhóm ít đóng góp / gây nhiễu nhất ($\Delta\text{PR-AUC}$ cao nhất) |
| :--- | :--- | :--- |
| **`Network-only`** | 5\. Quy mô & Chi phối (`Conv Scale`) ($-0.0033$) | 4\. Cây phản hồi (`Reply Tree`) ($+0.0003$) |
| **`Early Fusion L2`** | 1\. Bậc tương tác (`Degree`) ($-0.0013$) | 2\. Tầm ảnh hưởng (`PageRank`) ($+0.0002$) |
| **`Ext B2 (Toàn tập)`** | 1\. Bậc tương tác (`Degree`) ($-0.0046$) | 2\. Tầm ảnh hưởng (`PageRank`) ($-0.0030$) |
| **`Ext B2 (depth >= 3)`** | 1\. Bậc tương tác (`Degree`) ($-0.0084$) | 4\. Cây phản hồi (`Reply Tree`) ($-0.0049$) |

---

## 3. Phân tích bộ 4 biểu đồ trực quan hóa chuẩn 300 DPI

### 3.1 Hình 1 — Đường cong Precision–Recall trên tập Test (`figures/fig1_pr_curves.png`)

* Biểu đồ đặt 8 mô hình đại diện cạnh nhau cùng đường chuẩn không kỹ năng (`No-Skill / Majority Base Rate = 0.1696`).
* **Phân tầng rõ rệt thành 3 nhóm:**
  1. *Nhóm dẫn đầu (Ngữ cảnh hội thoại + Ngôn ngữ):* `Ext B2` ($\text{AP} = 0.4357$) và `Ext B1` ($\text{AP} = 0.4341$) giữ đường cong nằm cao nhất, bám sát phía trên `BERT-only` ($\text{AP} = 0.4319$) đặc biệt ở vùng Recall trung bình ($0.20 - 0.60$).
  2. *Nhóm trung bình (Ngôn ngữ & Fusion thuần):* `Late Fusion` ($\alpha = 0.05$, $\text{AP} = 0.4306$), `Early Fusion L2` ($\text{AP} = 0.4306$), `LightGBM Combined` ($\text{AP} = 0.4091$), và `TF-IDF + LR` ($\text{AP} = 0.4089$).
  3. *Nhóm đáy (Thuần mạng):* `Network-only` ($\text{AP} = 0.1666$) nằm sát và thậm chí thấp hơn đường chuẩn ngẫu nhiên $0.1696$ trên hầu hết dải Recall.


* Biểu đồ quét $\alpha \in [0.00, 1.00]$ (bước $0.05$) cho công thức $p_{\text{comb}} = (1 - \alpha)\,p_{\text{BERT}} + \alpha\,p_{\text{Network}}$ trên cả Validation và Test:
  * **Khung trái ($\text{PR-AUC}$):** Đường cong giữ gần như đi ngang quanh mức đỉnh ở vùng $\alpha \in [0.00, 0.10]$ (với $\alpha^* = 0.05$ chọn trên Validation), sau đó giảm đơn điệu khi tăng trọng số nhánh mạng và lao dốc mạnh khi $\alpha > 0.60$ về mức $0.1666$ tại $\alpha = 1.00$.
  * **Khung phải ($\text{F1-score}$):** $\text{Test F1}@T^*$ và $\text{Test F1}@0.50$ ổn định quanh $0.437 - 0.445$ ở vùng $\alpha \le 0.20$, rồi suy giảm dần về $0.2850$ tại $\alpha = 1.00$.
* **Ý nghĩa:** Kết quả trực quan chứng minh tín hiệu mạng thuần túy chỉ nên đóng vai trò bổ trợ tỷ trọng nhỏ ($\alpha \approx 0.05$) khi trộn xác suất tuyến tính.

### 3.3 Hình 3 — Biểu đồ Ablation Study 5 nhóm đặc trưng mạng (`figures/fig3_ablation_5groups.png`)

* Biểu đồ 4 khung sắp xếp nhất quán 5 nhóm từ trên xuống dưới (`1. Degree` $\rightarrow$ `5. Conv Scale`), mã hóa màu **Đỏ (âm = có ích)** và **Xanh (dương = gây nhiễu)**:
  * Ở 2 khung trên (`Network-only` và `Early Fusion L2`), các thanh ngắn (biên độ $\le 0.0033$) và có sự đan xen giữa thanh đỏ và thanh xanh.
  * Ở 2 khung dưới (`Ext B2 Full` và `Ext B2 @ depth >= 3`), **toàn bộ 5 thanh đều chuyển sang màu đỏ**, biên độ mở rộng gấp $2\text{--}6$ lần (đạt tới $-0.0084$ ở nhóm `1. Degree` trên nhánh sâu), minh họa trực quan cơ chế cộng hưởng giữa đặc trưng cấu trúc mạng và ngữ cảnh bình luận cha.

### 3.4 Hình 4 — Tổng hợp hiệu năng Baselines vs. Principled Fusion vs. Hướng B kèm 95% CI (`figures/fig4_baselines_vs_fusion_ci.png`)

* Biểu đồ thanh ngang kèm thanh sai số Bootstrap 95% CI (đồng bộ 100% với bảng kiểm định `HI03`) cho 12 mô hình trên cả hai độ đo `Test PR-AUC` và `Test F1@T*`, có đường gióng đứt khúc tại mốc tham chiếu `BERT-only` ($0.4319$ và $0.4374$):
  * **Về `Test PR-AUC`:** `Ext B2` ($0.4357$, 95% CI $[0.4056, 0.4674]$) và `Ext B1` ($0.4341$, 95% CI $[0.4029, 0.4653]$) là 2 mô hình duy nhất vượt mốc `BERT-only` ($0.4319$), trong khi các khoảng tin cậy 95% giao chồng đáng kể — phản ánh đúng bản chất chênh lệch nhỏ nhưng nhất quán về hướng cải thiện.
  * **Về `Test F1@T*`:** `Ext B1` dẫn đầu ($0.4424$, 95% CI $[0.4178, 0.4657]$), kế tiếp là `Late Fusion` ($\alpha = 0.05$, $0.4392$) và `BERT-only` ($0.4374$).

---

## 4. Kết luận & Hàm ý cho Giai đoạn 4

1. **Xác nhận vai trò của từng nhóm đặc trưng mạng:** **Nhóm 1 (`Degree`)** là trụ cột ổn định nhất khi kết hợp với ngôn ngữ, trong khi **Nhóm 2 (`PageRank`)** thường có biên độ đóng góp thấp nhất hoặc dư thừa nhẹ do trùng lặp thông tin bậc.
2. **Điều kiện để đặc trưng mạng phát huy tác dụng:** 15 đặc trưng tô-pô tĩnh chỉ thực sự tạo đóng góp dương đồng đều trên cả 5 nhóm khi đi kèm **ngữ cảnh bình luận cha (`Text-on-Graph`)**, đặc biệt trong các chuỗi đối thoại sâu (`depth >= 3`).
3. **Định hướng trình bày báo cáo tổng hợp & Demo:** Nên chọn `Ext B1` khi cần điểm cắt $\text{F1}@T^*$ cao nhất ($0.4424$) và `Ext B2` khi ưu tiên chất lượng xếp hạng xác suất ($\text{PR-AUC} = 0.4357$, nhánh sâu $0.4709$), đồng thời sử dụng trực tiếp bộ 4 hình 300 DPI bàn giao trong gói sản phẩm.

---

## 5. Danh mục sản phẩm bàn giao (`GD3_H04_Ablation_Charts_Hung_Outputs.zip`)

| Tên tệp trong gói bàn giao | Mô tả nội dung |
| :--- | :--- |
| `ablation_1_network_only.csv` | Bảng kết quả Ablation 5 nhóm cho nhánh `Network-only` |
| `ablation_2_early_fusion_l2.csv` | Bảng kết quả Ablation 5 nhóm cho nhánh `Early Fusion Block-L2` |
| `ablation_3_ext_b2_full.csv` | Bảng kết quả Ablation 5 nhóm cho nhánh `Ext B2` (Toàn tập & `depth >= 3`) |
| `ablation_master_all_branches.csv` | Bảng tổng hợp hợp nhất cả 3 nhánh Ablation |
| `late_fusion_alpha_sweep.csv` | Bảng quét trọng số $\alpha \in [0.00, 1.00]$ trên Validation và Test |
| `models_95ci_synced_hi03.csv` | Bảng tổng hợp 12 mô hình kèm 95% CI đồng bộ `HI03` |
| `figures/fig1_pr_curves.png` | Hình 1: Đường cong Precision–Recall trên tập Test (300 DPI) |
| `figures/fig2_late_fusion_alpha_curve.png` | Hình 2: Đường cong Late Fusion theo $\alpha$ (300 DPI) |
| `figures/fig3_ablation_5groups.png` | Hình 3: Biểu đồ Ablation Study 5 nhóm đặc trưng mạng (300 DPI) |
| `figures/fig4_baselines_vs_fusion_ci.png` | Hình 4: Biểu đồ tổng hợp Baselines vs. Fusion vs. Hướng B kèm 95% CI (300 DPI) |