# BÁO CÁO GIAI ĐOẠN 1: KIỂM TOÁN DỮ LIỆU & KHÓA NGUYÊN TẮC THỰC NGHIỆM CÔNG BẰNG

**Đề tài:** B.9. Detecting Toxic Conversations Using Network and Language Signals\
**Môn học:** Mạng xã hội – IS353.R11 (Nhóm 08)\
**Mục tiêu giai đoạn:** Giải quyết triệt để các góp ý của Giảng viên hướng dẫn về tính nhất quán trong thiết kế, chống rò rỉ dữ liệu/đồ thị, và thiết lập nguyên lý so sánh công bằng trước khi huấn luyện mô hình.

---

## 1. Kiểm toán Toàn vẹn Dữ liệu & Chống Rò rỉ Đồ thị (Data & Graph Integrity Audit)

Ở mốc Midterm 2, tổng số mẫu sau tiền xử lý là `24,299` dòng, trong khi tổng ba tập `Train + Validation + Test` chỉ đạt `23,414` dòng (chênh lệch `885` dòng), đồng thời đồ thị tương tác được trích xuất chung trên toàn bộ bảng dữ liệu trước khi chia tập. Giai đoạn 1 đã thực hiện kiểm toán toàn diện 3 khía cạnh để đảm bảo độ tin cậy tuyệt đối của dữ liệu đầu vào:

### 1.1. Giải trình dứt điểm 885 mẫu lệch phân chia (Split Discrepancy)

Từ `26,550` dòng nguyên bản trong `cad.csv`, sau khi loại bỏ các dòng khuyết nhãn chính (`meta.annotation_Primary`) hoặc nội dung trống/bị xóa (`[deleted]`, `[removed]`), tập dữ liệu còn `24,299` dòng hợp lệ. Kiểm tra chi tiết cột `meta.split` cho thấy:

* **23,414 dòng** thuộc 3 tập chuẩn dùng cho huấn luyện và đánh giá (`Train`, `Dev/Val`, `Test`).
* **885 dòng** còn lại mang các nhãn loại trừ sẵn từ tác giả bộ dữ liệu CAD (Vidgen et al., 2021), bao gồm:
  * `exclude_bot`: **568 dòng** (bình luận tự động từ bot Reddit).
  * `exclude_lang`: **316 dòng** (bình luận không phải tiếng Anh).
  * `exclude_image`: **1 dòng** (bình luận chỉ chứa hình ảnh).
  * *(Phân bố nhãn trong 885 dòng này: `798` mẫu Không độc hại và `87` mẫu Độc hại).*

**Biện pháp xử lý:** Toàn bộ `885` mẫu ngoài 3 split chuẩn được lọc bỏ dứt điểm **trước khi dựng đồ thị tương tác**, đảm bảo tổng kích thước dữ liệu sạch khớp 100% với tổng 3 tập (`13,582 + 4,525 + 5,307 = 23,414` mẫu).

### 1.2. Kiểm tra tính duy nhất của khóa định danh (Merge Integrity)

* Kiểm tra trùng lặp cho thấy khóa `utt_id` (`meta.id`) có **0 dòng trùng lặp** (duy nhất 100% trên toàn bộ `23,414` dòng), trong khi `msg_id` (`meta.info_id`) có `295` dòng trùng lặp.
* Do đó, pipeline chuẩn hóa chốt sử dụng `utt_id` kèm kiểm tra `validate='one_to_one'` khi ánh xạ 15 đặc trưng mạng vào từng tập, triệt tiêu hoàn toàn nguy cơ nhân bản dòng làm sai lệch số lượng mẫu đánh giá.

### 1.3. Kiểm chứng 0% Rò rỉ Hội thoại (Conversation-level Graph Leakage)

Nếu các bình luận thuộc cùng một cuộc hội thoại (`conversation_id`) bị chia cắt nằm rải rác giữa `Train` và `Test`, cấu trúc đồ thị `speaker–reply_to` sẽ bị rò rỉ thông tin từ tương lai hoặc từ tập kiểm thử vào tập huấn luyện. Kết quả kiểm tra giao cắt tập mã hội thoại giữa 3 split:

| Tập dữ liệu | Số bình luận | Số hội thoại duy nhất (`conversation_id`) | Số mẫu Không độc hại (0) | Số mẫu Độc hại (1) | Tỷ lệ lớp Độc hại |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 13,582 | 743 | 11,183 (82.34%) | 2,399 (17.66%) | 17.66% |
| **Validation (Dev)** | 4,525 | 304 | 3,730 (82.43%) | 795 (17.57%) | 17.57% |
| **Test** | 5,307 | 342 | 4,407 (83.04%) | 900 (16.96%) | 16.96% |
| **Tổng cộng** | **23,414** | **1,389** | **19,320 (82.51%)** | **4,094 (17.49%)** | **17.49%** |

* **Giao cắt hội thoại:** `Train ∩ Val = 0`, `Train ∩ Test = 0`, `Val ∩ Test = 0` (`DISJOINT_ZERO_OVERLAP`).
* **Biện pháp bảo vệ kép:** Mặc dù 3 tập đã hoàn toàn rời nhau theo `conversation_id`, pipeline vẫn thực thi trích xuất đồ thị `NetworkX` **độc lập trên từng split** (`train_df`, `val_df`, `test_df`), đồng thời chỉ `fit` các bộ biến đổi (`TfidfVectorizer`, `StandardScaler`, `Normalizer`) duy nhất trên tập `Train`. Cột nhãn gốc `primary_label_raw` (`IdentityDirectedAbuse`, `PersonDirectedAbuse`, `AffiliationDirectedAbuse`) cũng được bảo toàn để phục vụ phân tích phân khúc ở Giai đoạn 3.

---

## 2. Nguyên lý So sánh Công bằng (Unified Fair Comparison Protocol)

Để khắc phục tình trạng mỗi mô hình ở Midterm 2 dùng một không gian dò siêu tham số khác nhau và so sánh lệch ngưỡng quyết định (`0.50` ở Baseline vs. `0.54` ở Combined), Giai đoạn 1 khóa chặt **4 quy tắc bất biến** áp dụng đồng nhất cho toàn bộ mô hình:

1. **Tính tái lập tuyệt đối (Reproducibility):** Cố định `RANDOM_STATE = 42` trên toàn hệ thống (`random`, `numpy`, `torch`, `scikit-learn`, `lightgbm`). Loại bỏ mọi thao tác phụ thuộc thứ tự ngẫu nhiên của `set` khi trích xuất từ vựng đóng góp.
2. **Thống nhất không gian dò siêu tham số (`tune_lr`):** Tất cả mô hình tuyến tính đều sử dụng `LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=2000, random_state=42)` và dò trên **cùng một lưới điều chuẩn** $C \in \{0.01, 0.1, 0.5, 1.0, 5.0\}$. Giá trị $C^*$ tối ưu được chọn trên tập `Validation` dựa trên **Validation PR-AUC** (không phụ thuộc ngưỡng).
3. **Thống nhất chính sách chọn ngưỡng quyết định (`find_best_threshold`):** Mọi mô hình đều được đánh giá song song trên **cùng 2 chuẩn ngưỡng**:
   * **Ngưỡng cố định $T = 0.50$:** Ngưỡng xác suất mặc định.
   * **Ngưỡng tối ưu $T^*$ từ Validation:** Quét mịn $T \in [0.10, 0.90]$ (bước nhảy `0.01`) **duy nhất trên tập Validation** để tìm điểm tối đa hóa `Val F1-score`, sau đó áp nguyên ngưỡng $T^*$ này sang tập `Test` (tuyệt đối không chạm vào nhãn `y_test`).
4. **Bổ sung độ đo không phụ thuộc ngưỡng (`evaluate_fair`):** Bên cạnh `Precision`, `Recall`, `F1-score`, `Accuracy` và `Confusion Matrix`, mọi mô hình đều được đo bằng 2 chỉ số xếp hạng xác suất không chịu ảnh hưởng bởi ngưỡng cắt:
   * **PR-AUC (Average Precision):** Thước đo cốt lõi cho bài toán mất cân bằng lớp nghiêm trọng (83/17), có mức sàn đoán mò bằng đúng tỷ lệ lớp dương tính (`0.1696` trên Test).
   * **ROC-AUC:** Đo xác suất mô hình chấm điểm rủi ro cho một mẫu độc hại ngẫu nhiên cao hơn một mẫu sạch ngẫu nhiên (mức đoán mò bằng `0.5000`).

---

## 3. Tổng kết Đối chiếu Trước và Sau Chuẩn hóa Giai đoạn 1

| Tiêu chí phương pháp luận | Thực nghiệm Midterm 2 cũ | Chuẩn hóa Giai đoạn 1 (Final) |
| :--- | :--- | :--- |
| **Xử lý 885 mẫu lệch split** | Nằm lẫn trong bảng dữ liệu khi trích xuất mạng | Đã giải trình (`bot`/`lang`/`image`) và loại bỏ trước khi dựng đồ thị |
| **Phạm vi dựng đồ thị** | Dựng chung trên toàn bộ `df` | Kiểm chứng 0% giao cắt hội thoại + dựng đồ thị độc lập từng split |
| **Lưới tham số `C`** | Không đồng nhất (4 đến 10 cấu hình tùy mô hình) | Khóa chung 1 lưới $C \in \{0.01, 0.1, 0.5, 1.0, 5.0\}$, `balanced` |
| **Tiêu chí chọn cấu hình** | Chọn theo `Val F1@0.50` | Chọn theo `Val PR-AUC` (không phụ thuộc ngưỡng) |
| **Chính sách ngưỡng cắt** | Baselines để `0.50`, riêng Combined dò `0.54` | Báo cáo song song cả $T = 0.50$ và $T^*$ (dò trên Val) cho **tất cả** mô hình |
| **Thước đo đánh giá** | Chỉ có độ đo phụ thuộc ngưỡng (`P, R, F1, Acc`) | Bổ sung **PR-AUC** và **ROC-AUC** không phụ thuộc ngưỡng |