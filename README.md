# B-Score Model: Dự báo vỡ nợ khách hàng thẻ tín dụng

Trong dự án này, tôi xây dựng mô hình ước lượng xác suất vỡ nợ (Probability of Default, PD) cho khách hàng thẻ tín dụng, dựa trên thông tin khách hàng và lịch sử sử dụng, thanh toán trong 6 tháng. Phương pháp chính là biến đổi WoE, lựa chọn biến theo IV và hồi quy Logistic (Logistic Regression). Kết quả đầu ra được quy đổi thành điểm tín dụng.

| Chỉ số trên tập kiểm tra (7.500 khách hàng) | Giá trị |
|---|---|
| ROC-AUC | 0,7646 |
| Gini | 0,5291 |
| KS | 0,3964 |
| Recall nhóm vỡ nợ (ngưỡng PD 0,5) | 0,35 |

Toàn bộ phân tích nằm trong notebook [`B score model.ipynb`](B%20score%20project/B%20score%20model.ipynb).

## Mục lục

1. [Bài toán nghiệp vụ](#bài-toán-nghiệp-vụ)
2. [Dữ liệu](#dữ-liệu)
3. [Quy trình thực hiện](#quy-trình-thực-hiện)
4. [Phân tích khám phá dữ liệu](#phân-tích-khám-phá-dữ-liệu)
5. [Xây dựng đặc trưng và lựa chọn biến](#xây-dựng-đặc-trưng-và-lựa-chọn-biến)
6. [Mô hình hồi quy Logistic](#mô-hình-hồi-quy-logistic)
7. [Đánh giá mô hình](#đánh-giá-mô-hình)
8. [Quy đổi điểm tín dụng](#quy-đổi-điểm-tín-dụng)
9. [Nhận xét chính](#nhận-xét-chính)
10. [Hạn chế](#hạn-chế)
11. [Cấu trúc thư mục](#cấu-trúc-thư-mục)

## Bài toán nghiệp vụ

Với khách hàng đang sử dụng thẻ, tổ chức phát hành cần nhận diện sớm những tài khoản có nguy cơ không thanh toán được. B-Score (Behavioral Score) phục vụ mục đích này bằng cách khai thác hành vi trong quá khứ: tình trạng trả nợ, dư nợ sao kê và số tiền đã thanh toán.

Mô hình hướng đến ba việc:

- Ước lượng PD cho từng khách hàng.
- Phân nhóm khách hàng theo mức độ rủi ro.
- Cung cấp thêm một căn cứ nhất quán cho quyết định quản lý tín dụng.

Mô hình chỉ đóng vai trò hỗ trợ, không thay thế đánh giá của chuyên viên tín dụng.

## Dữ liệu

Dự án sử dụng file `UCI_Credit_Card.csv`, thuộc bộ dữ liệu [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) của UCI Machine Learning Repository. Dữ liệu ghi nhận khách hàng thẻ tín dụng tại Đài Loan từ tháng 4 đến tháng 9/2005.

- **Số quan sát:** 30.000 khách hàng, không có giá trị thiếu.
- **Số biến:** 23 biến gốc và 1 biến mục tiêu, sau khi bỏ cột `ID`.
- **Biến mục tiêu:** `DEFAULT` (tên gốc `default.payment.next.month`), bằng 1 nếu khách hàng vỡ nợ ở kỳ thanh toán tháng tiếp theo.
- **Tỷ lệ vỡ nợ:** 22,1% (6.636 khách hàng vỡ nợ, 23.364 khách hàng không vỡ nợ).

| Nhóm biến | Tên biến | Ý nghĩa |
|---|---|---|
| Hạn mức | `LIMIT_BAL` | Hạn mức tín dụng được cấp (Đài tệ) |
| Nhân khẩu học | `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | Giới tính, học vấn, tình trạng hôn nhân, tuổi |
| Tình trạng thanh toán | `PAY_1` đến `PAY_6` | Trạng thái trả nợ từ tháng 9 lùi về tháng 4/2005; giá trị dương là số tháng chậm trả |
| Dư nợ sao kê | `BILL_AMT1` đến `BILL_AMT6` | Số tiền trên sao kê từ tháng 9 lùi về tháng 4/2005 |
| Số tiền đã trả | `PAY_AMT1` đến `PAY_AMT6` | Số tiền thanh toán từ tháng 9 lùi về tháng 4/2005 |

Cột `PAY_0` trong file gốc được đổi tên thành `PAY_1` để thống nhất với các tháng còn lại.

![Cơ cấu nhóm khách hàng](B%20score%20project/chart_class_balance.png)

## Quy trình thực hiện

1. Đọc và làm sạch dữ liệu
2. Phân tích khám phá dữ liệu (EDA).
3. Chia tập huấn luyện và tập kiểm tra theo tỷ lệ 75/25
4. Phân nhóm biến (Fine Classing), tính WoE và IV trên tập huấn luyện.
5. Lựa chọn biến theo IV.
6. Biến đổi hai tập dữ liệu sang giá trị WoE.
7. Huấn luyện mô hình hồi quy Logistic.
8. Đánh giá mô hình trên tập kiểm tra.
9. Quy đổi kết quả thành điểm tín dụng và phân nhóm rủi ro.

## Phân tích khám phá dữ liệu

Các tỷ lệ trong phần này được tính trên toàn bộ 30.000 quan sát.

### Tình trạng thanh toán gần nhất

![Tỷ lệ vỡ nợ theo PAY_1](B%20score%20project/chart_repayment_status.png)

| `PAY_1` | Số khách hàng | Tỷ lệ vỡ nợ |
|---|---:|---:|
| Nhỏ hơn hoặc bằng 0 | 23.182 | 13,8% |
| 1 | 3.688 | 33,9% |
| 2 | 2.667 | 69,1% |
| 3 | 322 | 75,8% |
| Từ 4 trở lên | 141 | Dao động từ 50,0% đến 77,8% theo từng giá trị |

Tỷ lệ vỡ nợ tăng rõ rệt khi khách hàng chậm trả từ 1 đến 3 tháng. Từ 4 tháng trở lên, xu hướng không còn đơn điệu, một phần do mỗi nhóm có rất ít quan sát.

### Hạn mức tín dụng

![Tỷ lệ vỡ nợ theo hạn mức tín dụng](B%20score%20project/chart_credit_limit.png)

Khi chia `LIMIT_BAL` thành 5 nhóm theo phân vị, tỷ lệ vỡ nợ giảm dần từ 31,8% ở nhóm hạn mức thấp nhất xuống 13,8% ở nhóm cao nhất. Đây là mối liên hệ thống kê, không có nghĩa tăng hạn mức sẽ làm giảm rủi ro. Hạn mức có thể đã phản ánh đánh giá tín dụng trước đó của ngân hàng.

### Độ tuổi

![Tỷ lệ vỡ nợ theo độ tuổi](B%20score%20project/chart_age.png)

| Nhóm tuổi | 21–30 | 31–40 | 41–50 | 51–60 | Trên 60 |
|---|---:|---:|---:|---:|---:|
| Tỷ lệ vỡ nợ | 22,4% | 20,4% | 23,3% | 25,2% | 26,8% |

Chênh lệch giữa các nhóm tuổi nhỏ hơn nhiều so với chênh lệch theo tình trạng thanh toán hoặc hạn mức.

## Xây dựng đặc trưng và lựa chọn biến

### Credit Utilisation

Biến `UTILISATION` cho biết khách hàng đang dùng bao nhiêu phần hạn mức ở kỳ sao kê gần nhất:

```text
UTILISATION = BILL_AMT1 / LIMIT_BAL
```

### Fine Classing

- **Biến phân loại** (`SEX`, `EDUCATION`, `MARRIAGE`): giữ nguyên từng giá trị.
- **Tình trạng thanh toán** (`PAY_1` đến `PAY_6`): gộp các giá trị nhỏ hơn hoặc bằng 0 thành `No_Delinquency`, tách riêng từ 1 đến 5 tháng, và gộp từ 6 tháng trở lên.
- **Biến liên tục**: chia theo phân vị, tối đa 10 nhóm (các ngưỡng trùng nhau được loại bỏ).

### Weight of Evidence và Information Value

WoE thay mỗi nhóm bằng một giá trị thể hiện mức rủi ro tương đối. IV đo khả năng phân biệt hai nhóm khách hàng của từng biến.

```text
WoE = ln(tỷ trọng Good / tỷ trọng Bad)
IV  = Σ (tỷ trọng Good − tỷ trọng Bad) × WoE
```

Trong đó Good là `DEFAULT = 0` và Bad là `DEFAULT = 1`. Hệ số làm trơn 0,5 được dùng để tránh chia cho 0.

Ngưỡng phân nhóm, bảng WoE và IV chỉ được tính từ tập huấn luyện, sau đó áp dụng cho tập kiểm tra nhằm hạn chế rò rỉ dữ liệu (Data Leakage). Nhóm không xuất hiện trong tập huấn luyện được gán WoE trung bình của biến.

### Lựa chọn biến

Các biến có IV từ 0,02 trở lên được giữ lại, tổng cộng 16 biến.

| Biến được giữ lại | IV | Biến được giữ lại | IV |
|---|---:|---|---:|
| `PAY_1` | 0,872 | `PAY_AMT2` | 0,150 |
| `PAY_2` | 0,554 | `PAY_AMT3` | 0,123 |
| `PAY_3` | 0,418 | `PAY_AMT6` | 0,090 |
| `PAY_4` | 0,363 | `PAY_AMT4` | 0,085 |
| `PAY_5` | 0,338 | `PAY_AMT5` | 0,080 |
| `PAY_6` | 0,293 | `UTILISATION` | 0,077 |
| `LIMIT_BAL` | 0,193 | `EDUCATION` | 0,037 |
| `PAY_AMT1` | 0,165 | `BILL_AMT6` | 0,022 |

Các biến bị loại gồm `AGE`, `SEX`, `MARRIAGE` và `BILL_AMT1` đến `BILL_AMT5`.

`PAY_1` và `PAY_2` có IV trên 0,5, mức thường cần kiểm tra khả năng leakage. Theo mô tả dữ liệu, hai biến này phản ánh trạng thái tháng 9 và tháng 8, tức trước kỳ dự báo. Tuy vậy, khi áp dụng thực tế vẫn cần xác nhận thời điểm dữ liệu sẵn có.

## Mô hình hồi quy Logistic

Mô hình `LogisticRegression` của Scikit-learn được huấn luyện trên 22.500 quan sát với 16 biến đã biến đổi WoE, đặt `max_iter=1000` và giữ các tham số còn lại ở mặc định (bao gồm điều chuẩn L2).

| Biến | Hệ số | Biến | Hệ số |
|---|---:|---|---:|
| `PAY_1` | -0,7263 | `PAY_3` | -0,1815 |
| `EDUCATION` | -0,4012 | `PAY_5` | -0,1695 |
| `UTILISATION` | -0,2944 | `PAY_AMT6` | -0,1653 |
| `LIMIT_BAL` | -0,2883 | `PAY_AMT5` | -0,1379 |
| `PAY_AMT3` | -0,2224 | `PAY_AMT4` | -0,1326 |
| `PAY_AMT1` | -0,2130 | `PAY_4` | -0,1197 |
| `PAY_AMT2` | -0,2037 | `PAY_2` | -0,0682 |
| `PAY_6` | -0,1997 | `BILL_AMT6` | +0,3248 |

Vì WoE được định nghĩa là ln(Good / Bad) còn mô hình dự báo Bad, hệ số âm là dấu hợp lý: WoE càng cao thì PD càng thấp. `PAY_1` có hệ số lớn nhất về trị tuyệt đối.

Riêng `BILL_AMT6` có hệ số dương, ngược với kỳ vọng. Nguyên nhân có thể là đa cộng tuyến hoặc đóng góp yếu của biến này (IV 0,022), nhưng dự án chưa kiểm định. Biến cần được xem xét lại trước khi hoàn thiện mô hình.

## Đánh giá mô hình

### Khả năng phân biệt

| Chỉ số | Giá trị | Ý nghĩa |
|---|---:|---|
| ROC-AUC | 0,7646 | Xác suất mô hình chấm một khách hàng vỡ nợ rủi ro hơn một khách hàng không vỡ nợ, khi chọn ngẫu nhiên mỗi nhóm một người |
| Gini | 0,5291 | Bằng 2 × AUC − 1, đo khả năng xếp hạng rủi ro |
| KS | 0,3964 | Khoảng cách lớn nhất giữa hai phân phối tích lũy PD của nhóm Good và Bad |

### Phân loại tại ngưỡng PD 0,5

| | Dự báo Good | Dự báo Bad |
|---|---:|---:|
| **Thực tế Good** | 5.545 | 296 |
| **Thực tế Bad** | 1.084 | 575 |

| Nhóm | Precision | Recall | F1-score | Số quan sát |
|---|---:|---:|---:|---:|
| Không vỡ nợ | 0,84 | 0,95 | 0,89 | 5.841 |
| Vỡ nợ | 0,66 | 0,35 | 0,45 | 1.659 |

Accuracy đạt 0,82. Con số này cần đặt cạnh mức khoảng 0,78 nếu dự báo tất cả khách hàng đều không vỡ nợ.

Ở ngưỡng 0,5, mô hình bỏ sót 1.084 trên 1.659 khách hàng vỡ nợ. Nếu chi phí bỏ sót cao hơn chi phí cảnh báo nhầm, nên xem xét hạ ngưỡng. Ngưỡng phù hợp phụ thuộc vào khẩu vị rủi ro và chưa được tối ưu trong dự án.

## Quy đổi điểm tín dụng

Log-odds từ mô hình được quy đổi sang thang điểm với các tham số:

| Tham số | Giá trị |
|---|---:|
| Điểm cơ sở (`base_score`) | 600 |
| Odds cơ sở Good:Bad (`base_odds`) | 50:1 |
| Số điểm để odds tăng gấp đôi (`pdo`) | 20 |

```text
Factor = pdo / ln(2)
Offset = base_score − Factor × ln(base_odds)
Score  = Offset − Factor × log-odds(Bad)
```

Điểm càng cao thì rủi ro càng thấp. Kết quả trên tập kiểm tra:

| Nhóm rủi ro | Khoảng điểm | Số tài khoản | Tỷ lệ vỡ nợ thực tế | PD trung bình | Điểm trung bình |
|---|---|---:|---:|---:|---:|
| Very High Risk | ≤ 500 | 1.148 | 60,6% | 62,7% | 470,0 |
| High Risk | 500–550 | 4.687 | 18,3% | 17,4% | 533,8 |
| Medium Risk | 550–600 | 1.665 | 6,2% | 8,1% | 557,7 |
| Low Risk | 600–650 | 0 | – | – | – |
| Very Low Risk | > 650 | 0 | – | – | – |

Tỷ lệ vỡ nợ thực tế giảm dần khi điểm tăng và khá gần với PD trung bình của từng nhóm.

Không có tài khoản nào đạt trên 600 điểm, vì mức này tương ứng PD dưới khoảng 2%. Các ngưỡng phân nhóm hiện tại vì vậy chưa phù hợp với phân phối điểm và cần được thiết lập lại. Tên nhóm cũng chỉ mang tính tương đối: nhóm High Risk có tỷ lệ vỡ nợ 18,3%, thấp hơn mức chung 22,1%.

Phần này mới dừng ở việc tính tổng điểm từ log-odds. Dự án chưa xây dựng bảng Scorecard truyền thống gán điểm cho từng nhóm của từng biến.

## Nhận xét chính

- Lịch sử thanh toán là nhóm thông tin phân biệt rủi ro tốt nhất. Sáu biến `PAY_1` đến `PAY_6` đứng đầu về IV.
- Khách hàng chậm trả từ 2 tháng ở kỳ gần nhất có tỷ lệ vỡ nợ cao hơn nhiều so với nhóm không ghi nhận chậm trả.
- Hạn mức tín dụng thấp đi cùng tỷ lệ vỡ nợ cao hơn.
- Các biến nhân khẩu học có IV thấp. Chỉ `EDUCATION` vượt ngưỡng lựa chọn.
- Mô hình xếp hạng được rủi ro giữa các nhóm điểm, nhưng Recall còn thấp nếu dùng ngưỡng 0,5 để phân loại.

## Hạn chế

- **Tính đại diện:** Dữ liệu từ Đài Loan năm 2005, không thể áp dụng trực tiếp cho thị trường hoặc giai đoạn khác.
- **Kiểm định:** Mới đánh giá trên một lần chia train/test, chưa có Cross-validation, kiểm định Out-of-Time hay dữ liệu bên ngoài.
- **Định nghĩa vỡ nợ và cửa sổ thời gian:** Biến mục tiêu chỉ phản ánh kỳ thanh toán tháng kế tiếp.
- **Phân nhóm biến:** Chưa thực hiện Coarse Classing và chưa kiểm tra tính đơn điệu của WoE.
- **Đa cộng tuyến:** Các biến theo tháng có thể tương quan mạnh với nhau; chưa kiểm tra VIF hoặc ma trận tương quan.
- **Chất lượng dữ liệu:** `EDUCATION` (0, 5, 6) và `MARRIAGE` (0) có giá trị nằm ngoài mô tả của UCI. Sau khi bỏ `ID`, có 35 dòng trùng lặp chưa được xử lý.
- **Mất cân bằng lớp:** Nhóm vỡ nợ chiếm 22,1%, chưa áp dụng điều chỉnh trọng số hoặc ngưỡng.
- **Hiệu chỉnh và độ ổn định:** Chưa đánh giá Calibration và chỉ số PSI.
- **Sử dụng biến nhạy cảm:** Nếu triển khai thực tế, cần rà soát việc dùng các thuộc tính nhân khẩu học theo quy định về cho vay công bằng.

## Công nghệ sử dụng

- Python, Jupyter Notebook
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- SciPy (tính KS)

## Nguồn dữ liệu

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H>. Giấy phép CC BY 4.0.

## Tác giả

Dương Minh ([@duongminh975](https://github.com/duongminh975))
