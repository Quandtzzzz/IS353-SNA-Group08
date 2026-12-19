# BÁO CÁO GIAI ĐOẠN 3: PHÂN TÍCH PHÂN KHÚC (SUBGROUP ANALYSIS) & KIỂM ĐỊNH THỐNG KÊ BOOTSTRAP

* **Đề tài:** B.9 – Detecting Toxic Conversations Using Network and Language Signals
* **Nhóm thực hiện:** Nhóm 08 (Lớp IS353.R11)
* **Phụ trách phần thực nghiệm:** Võ Hồ Trung Quân (MSSV: 23521273)
* **Dữ liệu đầu vào:** `master_test_predictions.csv` ($5{,}307$ mẫu tập Test, $900$ mẫu độc hại — chiếm $16.96\%$)
* **Gói sản phẩm đính kèm:** `GD3_Subgroup_Analysis_Quan_Outputs.zip` ($7$ bảng CSV + $5$ biểu đồ $300\text{ DPI}$)

---

## 1. Mục tiêu & Thiết lập Thực nghiệm

Trên toàn bộ tập Test ($N = 5{,}307$), việc kết hợp tín hiệu mạng tĩnh hoặc ngữ cảnh bình luận cha chỉ tạo ra mức chênh lệch $\Delta\text{PR-AUC}$ rất nhỏ so với mô hình thuần văn bản `BERT-only` (`Ext B1`: $+0.0022$, $p = 0.366$; `Ext B2`: $+0.0037$, $p = 0.268$). Do đó, mục tiêu của **Phân tích Phân khúc (Subgroup Analysis)** là bóc tách hiệu năng của $6$ mô hình đại diện (`BERT-only`, `Network-only`, `Early Fusion (L2)`, `Late Fusion ($\alpha=0.05$)`, `Ext B1 (BERT+Parent)`, và `Ext B2 (Full)`) theo **4 lát cắt ngữ cảnh** nhằm trả lời câu hỏi: *Tín hiệu mạng và ngữ cảnh hội thoại thực sự phát huy tác dụng ở phân khúc nào, và gây nhiễu ở đâu?*

Bốn lát cắt được thiết lập bao gồm:

1. **Lát cắt 1 (`primary_label_raw`):** Phân loại hành vi gốc của bộ dữ liệu CAD ($3$ nhóm độc hại và $3$ nhóm sạch).
2. **Lát cắt 2 (`net_reply_tree_depth`):** Độ sâu cây phản hồi — Gốc ($\text{depth} = 0$), Nông ($\text{depth} = 1\text{–}2$), và Sâu ($\text{depth} \ge 3$).
3. **Lát cắt 3 (`net_is_reciprocal`):** Trạng thái tương tác — Một chiều ($\text{reciprocal} = 0$) và Hai chiều ($\text{reciprocal} = 1$).
4. **Lát cắt 4 (`word_count`):** Độ dài bình luận — Ngắn ($< 10$ từ), Trung bình ($10\text{–}29$ từ), và Dài ($\ge 30$ từ).

Toàn bộ các chênh lệch so với `BERT-only` ở Lát cắt 2–4 được kiểm chứng bằng **Paired Bootstrap ($1{,}000$ lần lặp, $\text{seed} = 42$)** để tính khoảng tin cậy $95\%$ ($\text{95\% CI}$) và trị số $p$ ($p$-value).

---

## 2. Lát cắt 1: Hiệu năng theo Nhãn hành vi gốc (`primary_label_raw`)

*Biểu đồ tham chiếu: `fig1_slice1_primary_label.png` | Bảng số liệu: `slice1a_abuse_recall.csv`, `slice1b_non_abuse_fpr.csv`*

| Nhóm hành vi độc hại | Số mẫu | `BERT-only` (`R@T*`) | `Early Fusion` (`R@T*`) | `Late Fusion` (`R@T*`) | `Ext B1` (`R@T*`) | `Ext B2` (`R@T*`) | `Network-only` (`R@T*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IdentityDirectedAbuse` | $482$ | $0.4979$ | $0.4855$ | $0.4959$ | **$0.5207$** | $0.4564$ | $0.9481$ |
| `AffiliationDirectedAbuse` | $217$ | $0.6728$ | $0.6590$ | $0.6728$ | **$0.6820$** | $0.6313$ | $0.8618$ |
| `PersonDirectedAbuse` | $201$ | $0.5473$ | $0.5224$ | $0.5473$ | **$0.5672$** | $0.4776$ | $0.9254$ |

| Nhóm hành vi sạch | Số mẫu | `BERT-only` (`FPR@0.50`) | `Early Fusion` (`FPR@0.50`) | `Late Fusion` (`FPR@0.50`) | `Ext B1` (`FPR@0.50`) | `Ext B2` (`FPR@0.50`) | `Network-only` (`FPR@T*`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Neutral` | $4{,}325$ | $0.2379$ | $0.2314$ | $0.2375$ | $0.2308$ | **$0.2294$** | $0.9286$ |
| `CounterSpeech` | $64$ | **$0.4531$** | $0.4844$ | **$0.4531$** | $0.4844$ | $0.4844$ | $0.9844$ |
| `Slur` | $18$ | $0.5000$ | **$0.4444$** | $0.5000$ | **$0.4444$** | **$0.4444$** | $0.8889$ |

### Nhận xét Lát cắt 1

* **Nhóm dễ và khó bắt nhất:** Mọi mô hình dùng BERT đều bắt tốt nhất nhóm công kích tổ chức/phe phái (`AffiliationDirectedAbuse`, $\text{Recall@T*} \approx 0.63\text{–}0.68$) và kém nhất ở nhóm công kích bản sắc (`IdentityDirectedAbuse`, $\text{Recall@T*} \approx 0.46\text{–}0.52$). Tại ngưỡng tối ưu $T^*$, `Ext B1 (BERT+Parent)` đạt độ phủ cao nhất trên cả $3$ loại hành vi độc hại.
* **Điểm mù nghiêm trọng về báo động giả (FPR):** Trên nhóm `Neutral`, tỷ lệ báo động giả giữ ở mức $22.9\%\text{–}23.8\%$ (và giảm xuống $17.0\%\text{–}20.1\%$ tại ngưỡng $T^*$). Tuy nhiên, trên hai nhóm nhạy cảm là `CounterSpeech` (phản biện) và `Slur` (chứa từ nhạy cảm nhưng không công kích), **FPR tăng vọt lên $44.4\%\text{–}50.0\%$** ở tất cả các mô hình. Điều này chứng tỏ cả văn bản đơn thuần lẫn đặc trưng mạng đều dễ bị đánh lừa bởi từ vựng nhạy cảm (lexical bias).
* **Hạn chế của `Network-only`:** Tuy `Network-only` có $\text{Recall@T*}$ đạt $86.2\%\text{–}94.8\%$, nhưng đi kèm với tỷ lệ báo động giả cực lớn ($88.9\%\text{–}98.4\%$), khẳng định tín hiệu mạng tĩnh không đủ khả năng phân tách độc hại khi đứng độc lập.

---

## 3. Lát cắt 2: Tác động của Độ sâu cây phản hồi (`net_reply_tree_depth`)

*Biểu đồ tham chiếu: `fig2_slice2_reply_depth.png` | Bảng số liệu: `slice2_reply_depth.csv`*

| Phân khúc độ sâu | Số mẫu (Độc hại) | `BERT-only` (`PR-AUC`) | `Early Fusion` ($\Delta$) | `Late Fusion` ($\Delta$) | `Ext B1` ($\Delta$) | `Ext B2` ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gốc ($\text{depth} = 0$)** | $423$ ($16.08\%$) | **$0.4108$** | $0.3960$ ($-0.0148^*$) | $0.4080$ ($-0.0028$) | $0.4081$ ($-0.0027$) | $0.3969$ ($-0.0139$) |
| **Nông ($\text{depth} = 1\text{–}2$)** | $3{,}342$ ($17.24\%$) | $0.4265$ | $0.4252$ ($-0.0013$) | $0.4260$ ($-0.0005$) | **$0.4288$** ($+0.0023$) | $0.4268$ ($+0.0003$) |
| **Sâu ($\text{depth} \ge 3$)** | $1{,}542$ ($16.60\%$) | $0.4541$ | $0.4570$ ($+0.0029$) | $0.4535$ ($-0.0006$) | $0.4633$ ($+0.0092^*$) | **$0.4709$** ($+0.0168^*$) |

*(Ghi chú: Dấu $*$ biểu thị chênh lệch $\Delta\text{PR-AUC}$ so với `BERT-only` đạt ý nghĩa thống kê với $p < 0.05$ qua Paired Bootstrap $1{,}000$ lần).*

### Nhận xét Lát cắt 2

* **Tại bình luận gốc ($\text{depth} = 0$):** Do không có bình luận cha và cấu trúc tương tác còn sơ khai, việc bổ sung tín hiệu mạng hoặc ngữ cảnh đều làm giảm hiệu năng xếp hạng (`ΔPR-AUC` âm trên toàn bộ $4$ mô hình mở rộng). Đặc biệt, `Early Fusion (L2)` làm tụt $-0.0148$ PR-AUC một cách có ý nghĩa thống kê ($p = 0.006$).
* **Xu hướng đảo chiều ở nhánh tranh luận sâu ($\text{depth} \ge 3$):** Khi hội thoại kéo dài từ $3$ tầng trở lên, `Ext B1 (BERT+Parent)` cải thiện PR-AUC thêm $+0.0092$ ($p = 0.002$) và `Ext B2 (Full)` cải thiện thêm $+0.0168$ ($p < 0.001$).
* **Phân biệt giữa xếp hạng (PR-AUC) và phân loại cứng (`F1@T*`):** Mức tăng $+0.0092$ đến $+0.0168$ tuy nhỏ về biên độ (dưới $2$ điểm phần trăm) nhưng là tín hiệu có thật về mặt xếp hạng rủi ro. Tuy nhiên, khi chuyển sang chốt nhãn nhị phân tại ngưỡng cố định $T^*$, chênh lệch về `F1@T*` của `Ext B1` ($0.4434$ vs. $0.4374$) và `Ext B2` ($0.4277$ vs. $0.4374$) đều **không đạt ý nghĩa thống kê ($p \ge 0.05$)**.

---

## 4. Lát cắt 3: Tác động của Tương tác hai chiều (`net_is_reciprocal`)

*Biểu đồ tham chiếu: `fig3_slice3_reciprocal.png` | Bảng số liệu: `slice3_reciprocal.csv`*

| Phân khúc tương tác | Số mẫu (Độc hại) | `BERT-only` (`PR-AUC`) | `Early Fusion` ($\Delta$) | `Late Fusion` ($\Delta$) | `Ext B1` ($\Delta$) | `Ext B2` ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Một chiều ($\text{reciprocal} = 0$)** | $3{,}619$ ($17.57\%$) | $0.4360$ | $0.4334$ ($-0.0026$) | $0.4353$ ($-0.0007$) | $0.4361$ ($+0.0001$) | **$0.4373$** ($+0.0013$) |
| **Hai chiều ($\text{reciprocal} = 1$)** | $1{,}688$ ($15.64\%$) | $0.4232$ | $0.4245$ ($+0.0013$) | $0.4212$ ($-0.0020$) | $0.4304$ ($+0.0072^*$) | **$0.4330$** ($+0.0098$) |

### Nhận xét Lát cắt 3

* Ở các bình luận **một chiều ($\text{reciprocal} = 0$)**, các mô hình kết hợp gần như đi ngang so với `BERT-only` ($\Delta\text{PR-AUC}$ chỉ từ $-0.0026$ đến $+0.0013$, $p > 0.79$).
* Ở các luồng **đối đáp qua lại trực tiếp giữa hai người ($\text{reciprocal} = 1$)**, việc đưa ngữ cảnh bình luận cha vào giúp `Ext B1` tăng $+0.0072$ PR-AUC và đạt ý nghĩa thống kê rất rõ ($p < 0.001$, $\text{95\% CI}: [+0.0031, +0.0118]$). Mô hình `Ext B2` đạt mức tăng cao hơn ($+0.0098$) nhưng có phương sai lớn hơn nên nằm sát ngưỡng ý nghĩa thống kê ($p = 0.058$, $\text{95\% CI}: [-0.0005, +0.0207]$).

---

## 5. Lát cắt 4: Hiệu năng theo Độ dài bình luận (`word_count`)

*Biểu đồ tham chiếu: `fig4_slice4_comment_length.png` | Bảng số liệu: `slice4_comment_length.csv`*

| Phân khúc độ dài | Số mẫu (Độc hại) | `BERT-only` (`PR-AUC`) | `Early Fusion` ($\Delta$) | `Late Fusion` ($\Delta$) | `Ext B1` ($\Delta$) | `Ext B2` ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ngắn ($< 10$ từ)** | $1{,}811$ ($11.87\%$) | $0.3409$ | **$0.3421$** ($+0.0012$) | $0.3402$ ($-0.0007$) | $0.3393$ ($-0.0016$) | $0.3415$ ($+0.0006$) |
| **Trung bình ($10\text{–}29$ từ)** | $2{,}050$ ($17.71\%$) | $0.4260$ | $0.4221$ ($-0.0039$) | $0.4224$ ($-0.0036$) | $0.4322$ ($+0.0062$) | **$0.4327$** ($+0.0067$) |
| **Dài ($\ge 30$ từ)** | $1{,}446$ ($22.27\%$) | $0.5170$ | $0.5152$ ($-0.0018$) | $0.5165$ ($-0.0005$) | $0.5152$ ($-0.0018$) | **$0.5177$** ($+0.0007$) |

### Nhận xét Lát cắt 4

* **Độ dài văn bản là yếu tố chi phối mạnh nhất đến hiệu năng:** Cả tỷ lệ độc hại ($11.87\% \rightarrow 22.27\%$) lẫn điểm PR-AUC của mọi mô hình đều tăng tịnh tiến rõ rệt theo số từ (`Ngắn` $\approx 0.34$, `Trung bình` $\approx 0.43$, `Dài` $\approx 0.52$).
* Ở nhóm bình luận **Ngắn ($< 10$ từ)**, các mô hình kết hợp vẫn chưa thể bù đắp khoảng trống ngữ nghĩa do thiếu chữ ($\Delta\text{PR-AUC}$ gần như bằng $0$). Ở nhóm **Trung bình ($10\text{–}29$ từ)**, `Ext B1` ($+0.0062$) và `Ext B2` ($+0.0067$) có cải thiện nhẹ nhưng kiểm định Bootstrap cho thấy chưa đạt ý nghĩa thống kê ($p = 0.112$ và $p = 0.250$).

---

*Biểu đồ tham chiếu: `fig5_summary_delta_prauc_heatmap.png` | Bảng số liệu: `slice5_bootstrap_significance.csv`, `all_subgroups_master_summary.csv`*

Bảng dưới đây trích lọc toàn bộ các chênh lệch về **PR-AUC** đạt ý nghĩa thống kê ($p < 0.05$) trên toàn tập và $8$ phân khúc thuộc Lát cắt 2–4:

| Phân khúc | Mô hình so với `BERT-only` | `BERT-only` | Điểm mô hình | $\Delta\text{PR-AUC}$ | Khoảng tin cậy $95\%$ | $p$-value | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gốc ($\text{depth} = 0$)** | `Early Fusion (L2)` | $0.4108$ | $0.3960$ | $-0.0148$ | $[-0.0292,\; -0.0035]$ | $0.006$ | **Giảm có ý nghĩa** (gây nhiễu) |
| **Sâu ($\text{depth} \ge 3$)** | `Ext B1 (BERT+Parent)` | $0.4541$ | $0.4633$ | $+0.0092$ | $[+0.0034,\; +0.0159]$ | $0.002$ | **Tăng có ý nghĩa** |
| **Sâu ($\text{depth} \ge 3$)** | `Ext B2 (Full)` | $0.4541$ | $0.4709$ | $+0.0168$ | $[+0.0058,\; +0.0285]$ | $< 0.001$ | **Tăng có ý nghĩa** |
| **Hai chiều ($\text{reciprocal} = 1$)** | `Ext B1 (BERT+Parent)` | $0.4232$ | $0.4304$ | $+0.0073$ | $[+0.0031,\; +0.0118]$ | $< 0.001$ | **Tăng có ý nghĩa** |

*(Lưu ý phụ: Ở thước đo `F1@T*`, `Late Fusion ($\alpha=0.05$)` đạt $p < 0.05$ tại một vài phân khúc như `Nông`, `Một chiều`, `Ngắn`, `Trung bình`, nhưng biên độ tăng chỉ từ $+0.0012$ đến $+0.0033$, tức $0.1\%\text{–}0.3\%$ — không mang lại giá trị cải thiện thực tiễn).*

---

## 7. Kết luận Khoa học cho Báo cáo Giai đoạn 4

Từ kết quả phân tích phân khúc và kiểm định thống kê Paired Bootstrap, có thể rút ra **3 kết luận khách quan cốt lõi**:

1. **Tín hiệu mạng tĩnh không mang lại lợi ích đồng đều và có thể gây nhiễu ở gốc hội thoại:** Tại các bình luận gốc ($\text{depth} = 0$), việc ghép trực tiếp đặc trưng mạng tĩnh (`Early Fusion (L2)`) làm giảm PR-AUC một cách có ý nghĩa thống kê ($-0.0148$, $p = 0.006$).
2. **Ngữ cảnh hội thoại thực sự phát huy tác dụng ở nhánh tranh luận sâu và đối đáp hai chiều:** Trong các chuỗi phản hồi sâu ($\text{depth} \ge 3$), `Ext B1` và `Ext B2` cải thiện PR-AUC lần lượt $+0.0092$ ($p = 0.002$) và $+0.0168$ ($p < 0.001$); tương tự, ở tương tác hai chiều ($\text{reciprocal} = 1$), `Ext B1` cải thiện $+0.0073$ ($p < 0.001$). Tuy mức tăng nhỏ về biên độ ($< 2$ điểm phần trăm) và chưa đủ để tạo khác biệt có ý nghĩa thống kê về `F1@T*` ($p \ge 0.05$), đây là bằng chứng thống kê rõ ràng cho thấy ngữ cảnh bình luận cha giúp cải thiện khả năng **xếp hạng rủi ro (risk ranking)** trong các cuộc tranh cãi kéo dài.
3. **Thách thức lớn nhất vẫn là ngữ nghĩa văn bản ngắn và báo động giả trên `CounterSpeech`/`Slur`:** Hiệu năng tụt sâu ở bình luận ngắn ($< 10$ từ, $\text{PR-AUC} \approx 0.34$) và tỷ lệ báo động giả gần $50\%$ ở `CounterSpeech` và `Slur` là hai điểm nghẽn chính cần được phân tích định tính sâu hơn ở phần Error Analysis (Lâm) và định hướng cải tiến ở tương lai.