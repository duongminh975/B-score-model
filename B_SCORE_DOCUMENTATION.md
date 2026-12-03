# B-SCORE MODEL DOCUMENTATION
## Xây dựng mô hình chấm điểm hành vi tín dụng và ước lượng xác suất vỡ nợ khách hàng thẻ tín dụng

**Phương pháp:** Weight of Evidence (WoE), Information Value (IV), Logistic Regression  
**Công cụ:** Python, Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Seaborn  
**Dữ liệu:** UCI – Default of Credit Card Clients

---

# 1. Tổng quan dự án (Project Overview)

## 1.1. Mục tiêu dự án

B-Score (Behavioral Score) là mô hình chấm điểm tín dụng dựa trên hành vi thực tế của khách hàng trong quá trình sử dụng sản phẩm tín dụng.

Khác với Application Score (A-Score), vốn đánh giá rủi ro tại thời điểm khách hàng đăng ký vay hoặc mở thẻ, B-Score tập trung khai thác dữ liệu phát sinh sau khi quan hệ tín dụng đã được thiết lập.

Đối với khách hàng thẻ tín dụng, các hành vi như tình trạng thanh toán, dư nợ sao kê, số tiền thanh toán và tỷ lệ sử dụng hạn mức có thể cung cấp thông tin quan trọng về khả năng trả nợ trong tương lai.

Mục tiêu của dự án là xây dựng mô hình ước lượng xác suất vỡ nợ (Probability of Default – PD) của khách hàng dựa trên lịch sử sử dụng và thanh toán thẻ tín dụng trong sáu tháng.

Dự án sử dụng phương pháp Weight of Evidence (WoE) để biến đổi dữ liệu, Information Value (IV) để đánh giá sức mạnh dự báo của các biến và Logistic Regression để ước lượng PD.

Kết quả cuối cùng được chuyển đổi thành điểm tín dụng (Credit Score), cho phép phân loại khách hàng theo các mức độ rủi ro khác nhau.

## 1.2. Kết quả tổng quan

| Chỉ số | Kết quả |
|---|---:|
| Tổng số quan sát | 30.000 |
| Tỷ lệ vỡ nợ | 22,12% |
| Số biến đầu vào sau lựa chọn | 16 |
| ROC-AUC | 0,7646 |
| Gini | 0,5291 |
| KS | 0,3964 |
| Recall nhóm vỡ nợ tại PD = 0,5 | 0,35 |

**Nhận định tổng quan:**

Mô hình có khả năng phân biệt tương đối tốt giữa khách hàng có và không có nguy cơ vỡ nợ. Đặc biệt, lịch sử thanh toán là nhóm thông tin có sức mạnh dự báo nổi bật nhất.

Tuy nhiên, Recall của nhóm vỡ nợ tại ngưỡng PD = 0,5 chỉ đạt 35%, cho thấy mô hình vẫn bỏ sót một tỷ lệ đáng kể khách hàng có nguy cơ. Vì vậy, việc lựa chọn ngưỡng cảnh báo cần được cân nhắc dựa trên chi phí rủi ro và mục tiêu quản trị của ngân hàng.

---

# 2. Bài toán nghiệp vụ (Business Understanding)

## 2.1. Why did I do this? – Tại sao cần xây dựng B-Score?

Trong hoạt động cho vay, việc đánh giá rủi ro không nên kết thúc tại thời điểm khách hàng được phê duyệt tín dụng.

Một khách hàng có hồ sơ tốt khi mở thẻ không đồng nghĩa với việc họ sẽ luôn duy trì khả năng thanh toán tốt trong tương lai.

Sau khi được cấp hạn mức, hành vi tài chính của khách hàng có thể thay đổi:

- Khách hàng bắt đầu thanh toán chậm hoặc phát sinh tình trạng quá hạn.
- Dư nợ tăng nhanh so với hạn mức được cấp.
- Số tiền thanh toán giảm dần qua các kỳ.
- Khách hàng liên tục sử dụng gần hết hạn mức tín dụng.
- Khả năng thanh toán suy giảm do những thay đổi trong tình hình tài chính cá nhân.

Nếu ngân hàng chỉ dựa vào thông tin tại thời điểm mở thẻ, những thay đổi này có thể không được phản ánh kịp thời trong đánh giá rủi ro.

Do đó, ngân hàng cần một hệ thống đánh giá có khả năng cập nhật rủi ro dựa trên hành vi thực tế của khách hàng.

B-Score giải quyết vấn đề này bằng cách sử dụng dữ liệu giao dịch và lịch sử thanh toán để:

1. Nhận diện sớm những khách hàng có dấu hiệu suy giảm khả năng thanh toán.
2. Ước lượng xác suất vỡ nợ trong kỳ tiếp theo.
3. Phân loại khách hàng theo mức độ rủi ro.
4. Hỗ trợ điều chỉnh hạn mức tín dụng và chiến lược quản lý khách hàng.
5. Hỗ trợ bộ phận quản lý nợ xác định đối tượng cần ưu tiên theo dõi.

## 2.2. Xác định bài toán mô hình hóa

Đây là bài toán Binary Classification và Probability Estimation.

Biến mục tiêu:

- `DEFAULT = 1`: Khách hàng vỡ nợ trong kỳ thanh toán tiếp theo.
- `DEFAULT = 0`: Khách hàng không vỡ nợ trong kỳ thanh toán tiếp theo.

Mô hình sử dụng dữ liệu hành vi trong sáu tháng trước kỳ dự báo để ước lượng:

\[
PD_i=P(DEFAULT_i=1|X_i)
\]

Trong đó:

- \(PD_i\): Xác suất vỡ nợ của khách hàng thứ \(i\).
- \(X_i\): Tập hợp đặc điểm và hành vi của khách hàng.
- \(DEFAULT_i\): Trạng thái vỡ nợ trong kỳ dự báo.

**Lưu ý về định nghĩa vỡ nợ:**

Trong bộ dữ liệu này, biến mục tiêu phản ánh trạng thái vỡ nợ được ghi nhận tại kỳ thanh toán tiếp theo theo định nghĩa của UCI. Không nên tự động đồng nhất định nghĩa này với chuẩn Default 90+ DPD hoặc định nghĩa default theo quy định nội bộ của một ngân hàng.

Khi triển khai thực tế, ngân hàng cần xác định rõ sự kiện vỡ nợ (Default Event), cửa sổ quan sát (Observation Window) và cửa sổ kết quả (Performance Window) phù hợp với chính sách tín dụng.

---

# 3. Dữ liệu và hiểu biết nghiệp vụ (Data Understanding)

## 3.1. Nguồn dữ liệu

Dự án sử dụng bộ dữ liệu **Default of Credit Card Clients** từ UCI Machine Learning Repository.

Nguồn: https://doi.org/10.24432/C55S3H

Dữ liệu ghi nhận thông tin của 30.000 khách hàng sử dụng thẻ tín dụng tại Đài Loan trong giai đoạn từ tháng 4 đến tháng 9 năm 2005.

| Đặc điểm | Giá trị |
|---|---|
| Tổng số khách hàng | 30.000 |
| Số biến đầu vào ban đầu | 23 |
| Biến mục tiêu | 1 |
| Số quan sát vỡ nợ | 6.636 |
| Số quan sát không vỡ nợ | 23.364 |
| Tỷ lệ vỡ nợ | 22,12% |
| Giá trị thiếu | Không có |

Cột `ID` được loại bỏ vì chỉ mang tính định danh và không cung cấp thông tin trực tiếp về rủi ro tín dụng.

## 3.2. Phân nhóm biến theo ý nghĩa nghiệp vụ

Các biến được chia thành bốn nhóm chính:

### A. Credit Limit

- `LIMIT_BAL`: Hạn mức tín dụng được ngân hàng cấp cho khách hàng.

Ý nghĩa nghiệp vụ:

Hạn mức tín dụng phản ánh một phần đánh giá tín dụng trước đó của ngân hàng. Khách hàng có hạn mức thấp có thể thuộc nhóm có hồ sơ tín dụng hoặc khả năng tài chính khác biệt so với nhóm được cấp hạn mức cao.

Tuy nhiên, cần lưu ý rằng mối quan hệ giữa hạn mức và tỷ lệ vỡ nợ chỉ phản ánh tương quan thống kê, không chứng minh rằng việc tăng hạn mức sẽ làm giảm rủi ro.

### B. Customer Demographics

- `SEX`: Giới tính.
- `EDUCATION`: Trình độ học vấn.
- `MARRIAGE`: Tình trạng hôn nhân.
- `AGE`: Độ tuổi.

Ý nghĩa nghiệp vụ:

Đây là những đặc điểm mô tả khách hàng, có thể giúp phân tích sự khác biệt về đặc điểm giữa các nhóm rủi ro.

Tuy nhiên, khả năng dự báo của các biến nhân khẩu học cần được kiểm định thực nghiệm và phải được xem xét dưới góc độ quy định về bảo vệ dữ liệu, công bằng trong cho vay và chính sách tín dụng.

### C. Repayment Status

- `PAY_1` đến `PAY_6`: Tình trạng thanh toán trong sáu tháng.

Đây là nhóm biến quan trọng nhất trong dự án.

Các biến phản ánh mức độ chậm thanh toán của khách hàng trong từng kỳ.

Ví dụ:

- Giá trị nhỏ hơn hoặc bằng 0: Không ghi nhận tình trạng chậm trả theo mã trạng thái trong bộ dữ liệu.
- Giá trị 1: Chậm thanh toán một tháng.
- Giá trị 2: Chậm thanh toán hai tháng.
- Giá trị 3: Chậm thanh toán ba tháng.

Ý nghĩa nghiệp vụ:

Lịch sử thanh toán phản ánh hành vi trả nợ thực tế thay vì chỉ dựa trên đặc điểm tại thời điểm đăng ký tín dụng.

Việc khách hàng liên tục chậm thanh toán hoặc mức độ chậm thanh toán tăng lên qua các tháng có thể là dấu hiệu suy giảm khả năng trả nợ.

Lưu ý: Giá trị âm, bằng 0 và các giá trị dương cần được hiểu theo mã hóa của bộ dữ liệu, không nên diễn giải mọi giá trị nhỏ hơn hoặc bằng 0 thành một trạng thái kinh tế giống hệt nhau nếu triển khai trên dữ liệu ngân hàng thực tế.

### D. Billing Amount and Payment Amount

- `BILL_AMT1` đến `BILL_AMT6`: Dư nợ sao kê trong sáu tháng.
- `PAY_AMT1` đến `PAY_AMT6`: Số tiền khách hàng đã thanh toán trong sáu tháng.

Ý nghĩa nghiệp vụ:

Hai nhóm biến này cung cấp thông tin về quy mô dư nợ và khả năng thực hiện nghĩa vụ thanh toán.

Ví dụ:

Một khách hàng có dư nợ cao nhưng vẫn thanh toán đầy đủ có thể có hồ sơ rủi ro khác với khách hàng có dư nợ tương tự nhưng số tiền thanh toán giảm liên tục.

Do đó, việc kết hợp dư nợ và số tiền thanh toán giúp mô hình có cái nhìn đầy đủ hơn về hành vi tín dụng.

## 3.3. Kết quả EDA và ý nghĩa nghiệp vụ

### A. Repayment Status và Default Rate

Kết quả phân tích cho thấy:

| PAY_1 | Số khách hàng | Default Rate |
|---|---:|---:|
| ≤ 0 | 23.182 | 13,8% |
| 1 | 3.688 | 33,9% |
| 2 | 2.667 | 69,1% |
| 3 | 322 | 75,8% |
| ≥ 4 | 141 | 50,0%–77,8% |

**What do the results tell us?**

Tỷ lệ vỡ nợ tăng mạnh khi tình trạng chậm thanh toán chuyển từ không ghi nhận quá hạn sang chậm một hoặc hai tháng.

Đặc biệt, nhóm chậm trả hai tháng có tỷ lệ vỡ nợ khoảng 69,1%, cao hơn đáng kể so với mức chung của toàn bộ danh mục.

Điều này cho thấy lịch sử thanh toán gần nhất có khả năng cung cấp tín hiệu rủi ro rất mạnh.

Đối với các nhóm chậm trả từ bốn tháng trở lên, tỷ lệ không tăng đơn điệu. Tuy nhiên, số lượng quan sát của các nhóm này khá nhỏ nên kết quả có thể biến động lớn.

**How can the bank use this result?**

Ngân hàng có thể sử dụng tình trạng thanh toán gần nhất để thiết lập các chỉ báo cảnh báo sớm (Early Warning Indicators).

Ví dụ:

- Khách hàng bắt đầu chậm trả: Tăng tần suất theo dõi.
- Khách hàng chậm trả liên tiếp: Đưa vào danh sách giám sát rủi ro.
- Khách hàng có mức độ quá hạn nghiêm trọng: Xem xét chuyển sang quy trình quản lý nợ phù hợp.

Các hành động trên là định hướng ứng dụng nghiệp vụ, cần được hiệu chỉnh theo chính sách và dữ liệu thực tế của ngân hàng.

### B. Credit Limit và Default Rate

Khi phân chia `LIMIT_BAL` thành năm nhóm theo phân vị, Default Rate giảm từ 31,8% ở nhóm hạn mức thấp nhất xuống 13,8% ở nhóm hạn mức cao nhất.

**What do the results tell us?**

Trong bộ dữ liệu, nhóm được cấp hạn mức cao có tỷ lệ vỡ nợ thấp hơn nhóm hạn mức thấp.

Một cách giải thích hợp lý là hạn mức tín dụng đã phản ánh một phần kết quả đánh giá khách hàng của tổ chức phát hành trước đó.

Do đó, `LIMIT_BAL` không chỉ thể hiện quy mô tín dụng mà còn có thể chứa thông tin về quá trình lựa chọn khách hàng của ngân hàng.

Tuy nhiên, đây là mối quan hệ tương quan và không thể kết luận rằng cấp hạn mức cao hơn sẽ trực tiếp làm giảm xác suất vỡ nợ.

### C. Age và Default Rate

Tỷ lệ vỡ nợ giữa các nhóm tuổi dao động từ khoảng 20,4% đến 26,8%.

**What do the results tell us?**

So với tình trạng thanh toán, độ tuổi có sự khác biệt về tỷ lệ vỡ nợ tương đối nhỏ.

Điều này gợi ý rằng hành vi tín dụng thực tế có thể cung cấp nhiều thông tin dự báo hơn một số đặc điểm nhân khẩu học trong bộ dữ liệu này.

---

# 4. Feature Engineering và Feature Selection

## 4.1. Why did I do this?

Dữ liệu gốc thường không trực tiếp phản ánh đầy đủ những đặc điểm có ý nghĩa đối với rủi ro tín dụng.

Ngoài ra, các biến có thang đo và phân phối khác nhau, khiến việc đưa trực tiếp chúng vào mô hình có thể gây khó khăn cho việc diễn giải và kiểm soát tính ổn định.

Vì vậy, dự án thực hiện hai nhiệm vụ:

1. Tạo thêm đặc trưng phản ánh hành vi sử dụng tín dụng.
2. Chuyển đổi và lựa chọn các biến có khả năng phân biệt giữa nhóm Good và Bad.

## 4.2. Feature Engineering – Credit Utilisation

Dự án xây dựng biến `UTILISATION`:

\[
UTILISATION=\frac{BILL\_AMT1}{LIMIT\_BAL}
\]

Trong đó:

- `BILL_AMT1`: Dư nợ sao kê gần nhất.
- `LIMIT_BAL`: Hạn mức tín dụng được cấp.

**How does this technique work?**

Credit Utilisation thể hiện tỷ lệ hạn mức mà khách hàng đang sử dụng.

Ví dụ:

Một khách hàng có hạn mức 100.000 và dư nợ sao kê 80.000 sẽ có tỷ lệ sử dụng hạn mức bằng 80%.

\[
UTILISATION=\frac{80.000}{100.000}=80\%
\]

Hai khách hàng có cùng dư nợ nhưng hạn mức khác nhau có thể có mức độ sử dụng tín dụng rất khác nhau.

Vì vậy, tỷ lệ này giúp chuẩn hóa quy mô dư nợ theo hạn mức được cấp.

**What do the results tell us?**

UTILISATION đạt IV = 0,077, cho thấy biến có khả năng phân biệt giữa hai nhóm khách hàng trong bộ dữ liệu.

Tuy nhiên, IV của biến này thấp hơn đáng kể so với các biến lịch sử thanh toán.

Điều này cho thấy tỷ lệ sử dụng hạn mức là một nguồn thông tin bổ sung, chứ không phải tín hiệu rủi ro mạnh nhất.

**How can the bank use this result?**

Ngân hàng có thể sử dụng Credit Utilisation để nhận diện những khách hàng thường xuyên sử dụng phần lớn hạn mức tín dụng.

Khi kết hợp với lịch sử thanh toán, chỉ số này có thể giúp phân biệt khách hàng có dư nợ cao nhưng vẫn thanh toán tốt với khách hàng vừa sử dụng gần hết hạn mức vừa bắt đầu chậm trả.

Lưu ý: Trong triển khai thực tế, cần kiểm tra trường hợp hạn mức bằng 0 và giới hạn giá trị bất thường của tỷ lệ sử dụng.

## 4.3. Fine Classing

Fine Classing là bước phân chia các biến thành những nhóm nhỏ ban đầu trước khi thực hiện WoE Transformation.

**Why did I do this?**

Các biến liên tục có thể chứa nhiều giá trị khác nhau. Việc phân chia thành các khoảng giúp đánh giá sự khác biệt về tỷ lệ vỡ nợ giữa từng nhóm khách hàng.

Đồng thời, đối với các biến phân loại có nhiều giá trị, việc chuẩn hóa và gộp nhóm giúp hạn chế tình trạng xuất hiện những nhóm có quá ít quan sát.

**How does this technique work?**

Dự án áp dụng cách phân nhóm sau:

- Biến phân loại: Giữ nguyên từng giá trị.
- Các biến `PAY_1` đến `PAY_6`: Gộp giá trị nhỏ hơn hoặc bằng 0 thành `No_Delinquency`, giữ riêng các mức chậm trả từ 1 đến 5 tháng và gộp từ 6 tháng trở lên.
- Biến liên tục: Chia theo phân vị, tối đa 10 nhóm. Các ngưỡng trùng nhau được loại bỏ.

Kết quả Fine Classing tạo ra các nhóm ban đầu để tính toán WoE và IV.

**Lưu ý:** Fine Classing chưa đồng nghĩa với Coarse Classing. Trong quy trình scorecard hoàn chỉnh, các nhóm ban đầu cần được xem xét và gộp lại dựa trên quy mô mẫu, xu hướng WoE, ý nghĩa nghiệp vụ và tính ổn định.

## 4.4. Weight of Evidence (WoE)

### Why did I do this?

WoE là một kỹ thuật phổ biến trong xây dựng Credit Scorecard.

Phương pháp này giúp chuyển đổi các nhóm dữ liệu thành giá trị số thể hiện mức độ tập trung tương đối của khách hàng Good và Bad.

Việc sử dụng WoE mang lại một số lợi ích:

- Chuẩn hóa cách biểu diễn các biến có thang đo khác nhau.
- Hỗ trợ mô hình Logistic Regression nắm bắt mối quan hệ phi tuyến giữa biến đầu vào và rủi ro.
- Tăng khả năng diễn giải mô hình.
- Tạo điều kiện xây dựng bảng điểm tín dụng.

### How does this technique work?

Trong dự án:

- Good: `DEFAULT = 0`.
- Bad: `DEFAULT = 1`.

WoE được tính theo công thức:

\[
WoE_i=\ln\left(\frac{Distribution\ of\ Good_i}{Distribution\ of\ Bad_i}\right)
\]

Trong đó:

\[
Distribution\ of\ Good_i=
\frac{Good_i}{Total\ Good}
\]

\[
Distribution\ of\ Bad_i=
\frac{Bad_i}{Total\ Bad}
\]

Ví dụ minh họa:

Giả sử một nhóm có:

- 800 khách hàng Good.
- 200 khách hàng Bad.
- Tổng Good trong tập huấn luyện: 8.000.
- Tổng Bad trong tập huấn luyện: 2.000.

Khi đó:

\[
Good\ Distribution=\frac{800}{8000}=0.1
\]

\[
Bad\ Distribution=\frac{200}{2000}=0.1
\]

\[
WoE=\ln(0.1/0.1)=0
\]

WoE bằng 0 cho thấy nhóm có tỷ trọng Good và Bad tương đương với toàn bộ tập dữ liệu.

**Cách diễn giải:**

- WoE > 0: Nhóm có tỷ trọng Good cao hơn tương đối.
- WoE < 0: Nhóm có tỷ trọng Bad cao hơn tương đối.
- WoE = 0: Nhóm có tỷ trọng Good và Bad tương đương.

Dự án sử dụng hệ số làm trơn 0,5 để hạn chế lỗi chia cho 0 khi một nhóm không có quan sát Good hoặc Bad.

Một điểm quan trọng là toàn bộ ngưỡng phân nhóm và bảng WoE được xây dựng từ tập Training, sau đó áp dụng cho tập Testing.

Điều này giúp hạn chế Data Leakage và đảm bảo mô hình không sử dụng thông tin từ tập kiểm tra để xây dựng quá trình biến đổi dữ liệu.

## 4.5. Information Value (IV)

### Why did I do this?

Sau khi tính WoE, cần xác định biến nào có khả năng phân biệt tốt giữa nhóm khách hàng Good và Bad.

Không phải tất cả các biến đều mang lại giá trị dự báo như nhau.

IV được sử dụng để đo lường sức mạnh phân biệt của từng biến.

### How does this technique work?

Công thức:

\[
IV=\sum_i(GoodDist_i-BadDist_i)\times WoE_i
\]

Trong đó:

- `GoodDist`: Tỷ trọng Good trong từng nhóm.
- `BadDist`: Tỷ trọng Bad trong từng nhóm.
- `WoE`: Giá trị Weight of Evidence của nhóm.

IV càng lớn thường cho thấy biến càng có khả năng phân biệt hai nhóm khách hàng.

Các ngưỡng tham khảo thường được sử dụng:

| IV | Khả năng phân biệt |
|---|---|
| Dưới 0,02 | Rất yếu |
| 0,02–0,10 | Yếu |
| 0,10–0,30 | Trung bình |
| 0,30–0,50 | Mạnh |
| Trên 0,50 | Rất mạnh |

Đây là các ngưỡng kinh nghiệm, không phải tiêu chuẩn đánh giá tuyệt đối.

### What do the results tell us?

Dự án lựa chọn các biến có IV từ 0,02 trở lên, giữ lại tổng cộng 16 biến.

| Biến | IV | Biến | IV |
|---|---:|---|---:|
| PAY_1 | 0,872 | PAY_AMT2 | 0,150 |
| PAY_2 | 0,554 | PAY_AMT3 | 0,123 |
| PAY_3 | 0,418 | PAY_AMT6 | 0,090 |
| PAY_4 | 0,363 | PAY_AMT4 | 0,085 |
| PAY_5 | 0,338 | PAY_AMT5 | 0,080 |
| PAY_6 | 0,293 | UTILISATION | 0,077 |
| LIMIT_BAL | 0,193 | EDUCATION | 0,037 |
| PAY_AMT1 | 0,165 | BILL_AMT6 | 0,022 |

Những biến bị loại gồm:

- `AGE`
- `SEX`
- `MARRIAGE`
- `BILL_AMT1` đến `BILL_AMT5`

**Các phát hiện quan trọng:**

1. PAY_1 có IV = 0,872, cao nhất trong tất cả các biến. Đây là bằng chứng cho thấy tình trạng thanh toán gần nhất có sức mạnh phân biệt rất lớn trong dữ liệu.
2. PAY_2 có IV = 0,554, cho thấy hành vi thanh toán của tháng trước cũng cung cấp thông tin quan trọng.
3. Các biến PAY_1 đến PAY_6 đều có IV tương đối cao, cho thấy lịch sử thanh toán trong nhiều kỳ là nguồn thông tin có giá trị.
4. Các biến nhân khẩu học có sức mạnh dự báo thấp hơn.
5. `UTILISATION` và `LIMIT_BAL` cung cấp thông tin bổ sung về mức độ sử dụng tín dụng và đặc điểm hạn mức.

**How can the bank use this result?**

Kết quả IV giúp ngân hàng xác định những nhóm dữ liệu cần ưu tiên trong quá trình xây dựng mô hình và hệ thống giám sát rủi ro.

Đặc biệt, lịch sử thanh toán nên được xem là một trong những nhóm thông tin cốt lõi khi đánh giá hành vi tín dụng của khách hàng thẻ.

Tuy nhiên, IV cao không đồng nghĩa với việc biến đó chắc chắn nên được đưa vào mô hình.

Các biến có IV rất cao cần được kiểm tra thêm về:

- Data Leakage.
- Mức độ tương quan với các biến khác.
- Tính ổn định theo thời gian.
- Khả năng giải thích về mặt nghiệp vụ.

Trong dự án, PAY_1 và PAY_2 có IV lớn hơn 0,5. Theo mô tả dữ liệu, đây là các trạng thái thanh toán trước kỳ dự báo, nhưng khi triển khai thực tế vẫn phải xác minh thời điểm dữ liệu thực sự có sẵn tại thời điểm chấm điểm.

---

# 5. Xây dựng mô hình Logistic Regression

## 5.1. Why did I do this?

Sau khi hoàn thành WoE Transformation và Feature Selection, bước tiếp theo là xây dựng mô hình có khả năng ước lượng PD cho từng khách hàng.

Logistic Regression được lựa chọn vì:

1. Phù hợp với bài toán dự báo nhị phân.
2. Cung cấp xác suất dự báo thay vì chỉ đưa ra nhãn Good hoặc Bad.
3. Có khả năng diễn giải thông qua hệ số hồi quy.
4. Phù hợp với phương pháp xây dựng Credit Scorecard truyền thống.
5. Dễ dàng chuyển đổi kết quả sang thang điểm tín dụng.

## 5.2. How does Logistic Regression work?

Logistic Regression mô hình hóa mối quan hệ giữa các biến đầu vào và xác suất xảy ra sự kiện vỡ nợ.

Đầu tiên, mô hình tính toán Linear Predictor:

\[
z=\beta_0+\beta_1X_1+\beta_2X_2+\cdots+\beta_nX_n
\]

Sau đó, sử dụng hàm Sigmoid để chuyển đổi kết quả thành xác suất:

\[
PD=\frac{1}{1+e^{-z}}
\]

Trong đó:

- \(\beta_0\): Intercept.
- \(\beta_i\): Hệ số hồi quy.
- \(X_i\): Giá trị WoE của biến đầu vào.
- PD: Xác suất vỡ nợ dự báo.

Vì biến mục tiêu trong dự án là `DEFAULT = 1`, mô hình ước lượng xác suất thuộc nhóm Bad.

## 5.3. Model Training

Các thông số chính:

| Thành phần | Giá trị |
|---|---|
| Train/Test Split | 75% / 25% |
| Training samples | 22.500 |
| Testing samples | 7.500 |
| Input variables | 16 |
| Model | Logistic Regression |
| Max iterations | 1.000 |
| Regularization | L2 (mặc định của Scikit-learn) |

Mô hình được huấn luyện trên 22.500 quan sát đã được biến đổi WoE.

Toàn bộ quá trình biến đổi dữ liệu được xây dựng từ tập huấn luyện và áp dụng sang tập kiểm tra.

## 5.4. Interpreting Model Coefficients

Các hệ số Logistic Regression:

| Biến | Coefficient | Biến | Coefficient |
|---|---:|---|---:|
| PAY_1 | -0,7263 | PAY_3 | -0,1815 |
| EDUCATION | -0,4012 | PAY_5 | -0,1695 |
| UTILISATION | -0,2944 | PAY_AMT6 | -0,1653 |
| LIMIT_BAL | -0,2883 | PAY_AMT5 | -0,1379 |
| PAY_AMT3 | -0,2224 | PAY_AMT4 | -0,1326 |
| PAY_AMT1 | -0,2130 | PAY_4 | -0,1197 |
| PAY_AMT2 | -0,2037 | PAY_2 | -0,0682 |
| PAY_6 | -0,1997 | BILL_AMT6 | +0,3248 |

### How should we interpret these coefficients?

Một điểm quan trọng khi sử dụng WoE là cách định nghĩa:

\[
WoE=\ln(Good/Bad)
\]

Trong khi Logistic Regression dự báo xác suất Bad.

Do đó, nếu WoE tăng, điều đó thường có nghĩa là nhóm khách hàng đang có đặc điểm tốt hơn tương đối.

Vì vậy, hệ số âm là dấu phù hợp với kỳ vọng:

- WoE tăng.
- Log-odds của Bad giảm.
- PD giảm.

### What do the results tell us?

`PAY_1` có hệ số lớn nhất về trị tuyệt đối (-0,7263).

Điều này cho thấy tình trạng thanh toán gần nhất có đóng góp đáng kể vào kết quả dự báo của mô hình.

Các biến PAY_2 đến PAY_6 cũng có hệ số âm, phù hợp với hướng diễn giải của WoE.

Tuy nhiên, cần phân biệt giữa hệ số hồi quy và mức độ quan trọng tuyệt đối của biến. Hệ số còn phụ thuộc vào cách biến đổi và tương quan với các biến khác.

### Một vấn đề cần kiểm tra: BILL_AMT6

`BILL_AMT6` có hệ số dương (+0,3248), trái với kỳ vọng ban đầu nếu xét theo cách diễn giải WoE.

Có thể có một số nguyên nhân:

- Tương quan với các biến dư nợ và thanh toán khác.
- Đa cộng tuyến.
- Tác động điều kiện khi các biến khác đã được đưa vào mô hình.
- Mức độ đóng góp yếu của biến này.

IV của BILL_AMT6 chỉ đạt 0,022, tức nằm ngay sát ngưỡng lựa chọn.

Do đó, cần kiểm tra thêm ma trận tương quan, VIF và độ ổn định hệ số trước khi quyết định giữ lại biến này trong một mô hình triển khai thực tế.

---

# 6. Đánh giá mô hình (Model Evaluation)

## 6.1. Why did I do this?

Một mô hình có thể tạo ra PD cho từng khách hàng nhưng điều đó không đồng nghĩa với việc mô hình có khả năng đánh giá rủi ro tốt.

Ngân hàng cần biết:

- Mô hình có phân biệt được khách hàng rủi ro cao và thấp không?
- Khả năng nhận diện khách hàng thực sự vỡ nợ là bao nhiêu?
- Mô hình có bỏ sót quá nhiều khách hàng rủi ro không?
- Kết quả dự báo có đủ hữu ích để hỗ trợ quyết định tín dụng không?

Do đó, dự án sử dụng nhiều chỉ số đánh giá thay vì chỉ dựa vào Accuracy.

## 6.2. ROC-AUC

ROC-AUC đo khả năng phân biệt giữa hai nhóm Good và Bad trên nhiều ngưỡng phân loại khác nhau.

Kết quả:

\[
AUC=0.7646
\]

**Interpretation:**

Có thể diễn giải AUC = 0,7646 là xác suất mô hình xếp một khách hàng Bad ngẫu nhiên có điểm rủi ro cao hơn một khách hàng Good ngẫu nhiên vào khoảng 76,46%.

Điều này cho thấy mô hình có khả năng phân biệt tương đối tốt giữa hai nhóm khách hàng.

Tuy nhiên, AUC không phản ánh trực tiếp việc PD có được hiệu chỉnh chính xác hay không.

## 6.3. Gini Coefficient

Gini được tính từ AUC:

\[
Gini=2\times AUC-1
\]

\[
Gini=2\times0.7646-1=0.5292
\]

Kết quả thực tế của project là 0,5291 do sai khác làm tròn.

**Interpretation:**

Gini = 0,5291 cho thấy mô hình có khả năng xếp hạng rủi ro ở mức tương đối tốt.

Gini thường được sử dụng trong lĩnh vực tín dụng để đánh giá khả năng phân biệt của scorecard.

## 6.4. Kolmogorov-Smirnov (KS)

KS đo khoảng cách lớn nhất giữa hai phân phối tích lũy của nhóm Good và Bad theo điểm hoặc xác suất rủi ro.

\[
KS=\max|F_{Bad}(x)-F_{Good}(x)|
\]

Kết quả:

\[
KS=0.3964
\]

**Interpretation:**

KS = 0,3964 tương đương khoảng cách phân biệt lớn nhất giữa hai phân phối tích lũy là 39,64 điểm phần trăm.

Chỉ số này cho thấy mô hình có khả năng tách biệt hai nhóm khách hàng ở một mức độ nhất định.

Trong ngân hàng, KS thường được sử dụng để theo dõi sức mạnh phân biệt của mô hình và đánh giá sự thay đổi hiệu suất theo thời gian.

## 6.5. Classification Performance

Dự án sử dụng ngưỡng PD = 0,5 để chuyển đổi xác suất dự báo thành nhãn phân loại.

| | Predicted Good | Predicted Bad |
|---|---:|---:|
| Actual Good | 5.545 | 296 |
| Actual Bad | 1.084 | 575 |

Các chỉ số:

| Nhóm | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Good | 0,84 | 0,95 | 0,89 |
| Bad | 0,66 | 0,35 | 0,45 |

Accuracy đạt khoảng 81,6%, tương đương 0,82.

### What do the results tell us?

Điểm đáng chú ý nhất không phải Accuracy mà là Recall của nhóm Bad.

Recall Bad = 0,35 có nghĩa là mô hình chỉ nhận diện được khoảng 35% khách hàng thực sự vỡ nợ tại ngưỡng PD = 0,5.

Trong khi đó, 1.084 khách hàng Bad bị phân loại nhầm thành Good.

Điều này cho thấy ngưỡng 0,5 chưa phù hợp nếu mục tiêu chính của ngân hàng là giảm thiểu số lượng khách hàng rủi ro bị bỏ sót.

### How can the bank use this result?

Ngân hàng không nhất thiết phải sử dụng ngưỡng PD = 0,5 trong mọi trường hợp.

Ngưỡng phân loại cần phụ thuộc vào:

- Chi phí của một khách hàng vỡ nợ bị bỏ sót.
- Chi phí quản lý một khách hàng bị cảnh báo nhầm.
- Năng lực xử lý của bộ phận quản lý rủi ro và thu hồi nợ.
- Khẩu vị rủi ro (Risk Appetite).
- Mục tiêu kinh doanh.

Ví dụ:

Nếu ngân hàng ưu tiên phát hiện sớm khách hàng có nguy cơ vỡ nợ, có thể xem xét giảm ngưỡng cảnh báo để tăng Recall.

Tuy nhiên, việc giảm ngưỡng cũng làm tăng số lượng khách hàng bị cảnh báo nhầm.

Do đó, ngân hàng cần đánh giá sự đánh đổi giữa Recall và Precision thông qua ROC Curve, Precision-Recall Curve và phân tích chi phí kinh doanh.

---

# 7. Quy đổi PD thành Credit Score

## 7.1. Why did I do this?

PD là một xác suất, nhưng trong hoạt động quản trị tín dụng, việc sử dụng một thang điểm trực quan có thể giúp các bộ phận nghiệp vụ dễ dàng phân nhóm và so sánh rủi ro khách hàng.

Credit Score giúp chuyển đổi kết quả mô hình thành một chỉ số định lượng thống nhất.

Thông thường:

- Điểm cao: Rủi ro thấp.
- Điểm thấp: Rủi ro cao.

## 7.2. How does this technique work?

Dự án sử dụng phương pháp Score Scaling dựa trên Log-odds.

Các tham số:

| Tham số | Giá trị |
|---|---:|
| Base Score | 600 |
| Base Odds (Good:Bad) | 50:1 |
| Points to Double the Odds (PDO) | 20 |

Trong đó:

- Base Score: Điểm chuẩn tại mức Odds cơ sở.
- Base Odds: Tỷ lệ Good so với Bad tại điểm chuẩn.
- PDO: Số điểm cần tăng để Odds Good:Bad tăng gấp đôi.

### Bước 1. Tính Factor

\[
Factor=\frac{PDO}{\ln(2)}
\]

\[
Factor=\frac{20}{\ln(2)}
\]

### Bước 2. Tính Offset

\[
Offset=BaseScore-Factor\times\ln(BaseOdds)
\]

### Bước 3. Tính Score

Do Logistic Regression dự báo Bad và Score được thiết kế sao cho điểm cao tương ứng với rủi ro thấp:

\[
Score=Offset-Factor\times\log\left(\frac{PD}{1-PD}\right)
\]

Trong đó:

\[
\log\left(\frac{PD}{1-PD}\right)
\]

là Log-odds của Bad.

Khi PD tăng, Log-odds của Bad tăng và Credit Score giảm.

Ngược lại, khi PD giảm, Credit Score tăng.

## 7.3. Risk Segmentation

Dựa trên điểm số, dự án chia khách hàng thành năm nhóm:

| Risk Group | Score Range |
|---|---|
| Very High Risk | ≤ 500 |
| High Risk | 500–550 |
| Medium Risk | 550–600 |
| Low Risk | 600–650 |
| Very Low Risk | > 650 |

Kết quả trên tập kiểm tra:

| Risk Group | Số khách hàng | Actual Default Rate | Average PD | Average Score |
|---|---:|---:|---:|---:|
| Very High Risk | 1.148 | 60,6% | 62,7% | 470,0 |
| High Risk | 4.687 | 18,3% | 17,4% | 533,8 |
| Medium Risk | 1.665 | 6,2% | 8,1% | 557,7 |
| Low Risk | 0 | – | – | – |
| Very Low Risk | 0 | – | – | – |

## 7.4. What do the results tell us?

Có ba điểm đáng chú ý:

**Thứ nhất, khả năng phân nhóm rủi ro.**

Default Rate thực tế giảm khi điểm tín dụng tăng:

- Very High Risk: 60,6%.
- High Risk: 18,3%.
- Medium Risk: 6,2%.

Điều này cho thấy Credit Score có khả năng phân tầng khách hàng theo mức độ rủi ro.

**Thứ hai, mức độ phù hợp giữa PD dự báo và Default Rate thực tế.**

Ở nhóm Very High Risk, PD trung bình là 62,7%, trong khi Default Rate thực tế là 60,6%.

Ở nhóm High Risk, hai con số lần lượt là 17,4% và 18,3%.

Đây là dấu hiệu tích cực ban đầu về khả năng phân nhóm và ước lượng rủi ro.

Tuy nhiên, sự gần nhau giữa PD và Default Rate ở một số nhóm chưa đủ để kết luận mô hình đã được Calibration tốt. Cần kiểm tra thêm trên nhiều nhóm PD và dữ liệu ngoài mẫu.

**Thứ ba, hệ thống ngưỡng điểm chưa phù hợp hoàn toàn.**

Không có khách hàng nào đạt trên 600 điểm.

Nguyên nhân là mức điểm trên 600 tương ứng với mức PD tương đối thấp theo thang điểm đã thiết lập.

Điều này cho thấy các ngưỡng Risk Segmentation ban đầu chưa phù hợp với phân phối điểm thực tế.

Do đó, cần hiệu chỉnh lại các khoảng điểm dựa trên phân phối PD, Score và mục tiêu quản trị rủi ro.

## 7.5. How can the bank use Credit Score?

Sau khi được hiệu chỉnh và kiểm định, ngân hàng có thể sử dụng điểm tín dụng để:

- Phân nhóm khách hàng theo mức độ rủi ro.
- Xác định khách hàng cần được giám sát thường xuyên.
- Hỗ trợ quyết định điều chỉnh hạn mức tín dụng.
- Thiết kế các chiến lược chăm sóc và quản lý khách hàng theo từng nhóm.
- Hỗ trợ bộ phận Collections ưu tiên nguồn lực cho nhóm có nguy cơ cao.

Ví dụ về định hướng ứng dụng:

| Risk Group | Định hướng quản lý |
|---|---|
| Very High Risk | Ưu tiên rà soát, cảnh báo và quản lý nợ |
| High Risk | Tăng cường theo dõi, đánh giá lại hạn mức |
| Medium Risk | Giám sát định kỳ |
| Low Risk | Duy trì theo dõi thông thường |
| Very Low Risk | Duy trì chính sách phù hợp với khẩu vị rủi ro |

Đây chỉ là định hướng minh họa. Ngưỡng điểm và hành động thực tế cần được xác định theo chính sách ngân hàng, kết quả kiểm định và các quy định liên quan.

**Giới hạn của dự án:** Phần Score Scaling mới chuyển đổi Log-odds thành điểm tổng thể. Dự án chưa xây dựng bảng Traditional Scorecard phân bổ điểm cho từng nhóm WoE của từng biến.

---

# 8. Ứng dụng B-Score trong hoạt động ngân hàng

Đây là phần kết nối kết quả mô hình với quy trình quản trị tín dụng thực tế.

## 8.1. Early Warning System

Một trong những ứng dụng quan trọng nhất của B-Score là xây dựng hệ thống cảnh báo sớm.

Thay vì đợi khách hàng phát sinh nợ xấu, ngân hàng có thể sử dụng PD và các biến hành vi để nhận diện sự suy giảm chất lượng tín dụng.

Ví dụ:

- PAY_1 tăng: Khách hàng bắt đầu phát sinh chậm thanh toán.
- PAY_1 và PAY_2 cùng ở mức cao: Có dấu hiệu chậm thanh toán kéo dài.
- UTILISATION tăng: Khách hàng đang sử dụng tỷ trọng hạn mức lớn hơn.
- PAY_AMT giảm: Số tiền thanh toán có dấu hiệu suy giảm.

Khi kết hợp các tín hiệu này với PD, ngân hàng có thể xây dựng danh sách khách hàng cần theo dõi.

## 8.2. Credit Limit Management

B-Score có thể cung cấp thêm thông tin hỗ trợ quyết định điều chỉnh hạn mức.

Ví dụ:

- Khách hàng có PD thấp và lịch sử thanh toán ổn định: Có thể được xem xét trong chính sách tăng hạn mức.
- Khách hàng có PD tăng: Cần đánh giá lại hạn mức và mức độ phơi nhiễm tín dụng.
- Khách hàng có PD cao: Có thể cần áp dụng biện pháp kiểm soát phù hợp theo chính sách.

Việc điều chỉnh hạn mức không nên chỉ dựa trên một chỉ số PD mà cần kết hợp với khả năng trả nợ, mức độ phơi nhiễm, hành vi sử dụng thẻ và chính sách cấp tín dụng.

## 8.3. Collections Strategy

Kết quả B-Score có thể hỗ trợ phân bổ nguồn lực cho hoạt động quản lý và thu hồi nợ.

Ví dụ:

Khách hàng có PD tăng nhưng chưa phát sinh quá hạn nghiêm trọng có thể được đưa vào nhóm Early Collection.

Khách hàng đã phát sinh tình trạng chậm trả kéo dài có thể được ưu tiên theo dõi và chuyển sang quy trình Collections phù hợp.

Điều này giúp ngân hàng tập trung nguồn lực vào những tài khoản có mức độ rủi ro cao thay vì áp dụng cùng một chiến lược cho toàn bộ khách hàng.

Tuy nhiên, B-Score không thay thế Collections Model. Nếu ngân hàng muốn tối ưu thứ tự ưu tiên liên hệ hoặc xác suất thu hồi nợ, cần phát triển thêm mô hình Collections riêng với biến mục tiêu phù hợp.

## 8.4. Portfolio Risk Monitoring

B-Score cũng có thể được sử dụng để theo dõi chất lượng danh mục thẻ tín dụng.

Một số chỉ số có thể theo dõi:

- Average PD.
- Distribution of Credit Score.
- Percentage of High-Risk Customers.
- Default Rate by Risk Segment.
- Migration Between Risk Grades.
- Changes in Repayment Behaviour.

Ví dụ, nếu tỷ trọng khách hàng thuộc nhóm High Risk tăng liên tục trong nhiều kỳ, đây có thể là dấu hiệu cho thấy chất lượng danh mục đang suy giảm.

Ngân hàng có thể sử dụng thông tin này để đánh giá lại chính sách tín dụng, hạn mức và chiến lược quản lý rủi ro.

---

# 9. Hạn chế và hướng phát triển (Limitations & Future Improvements)

Một mô hình tín dụng không chỉ cần có khả năng dự báo tốt mà còn phải đảm bảo tính ổn định, khả năng giải thích và mức độ phù hợp với môi trường triển khai.

Dự án hiện tại vẫn có một số hạn chế cần được giải quyết.

## 9.1. Data Representativeness

Dữ liệu được thu thập tại Đài Loan trong năm 2005.

Do đó, mô hình không thể được sử dụng trực tiếp để đánh giá khách hàng của các ngân hàng Việt Nam hiện nay.

**Hướng cải thiện:**

Sử dụng dữ liệu tín dụng thực tế hoặc dữ liệu mô phỏng có cấu trúc phù hợp với danh mục khách hàng mục tiêu để kiểm định lại mô hình.

## 9.2. Coarse Classing

Dự án mới thực hiện Fine Classing, chưa hoàn thành Coarse Classing.

**Hướng cải thiện:**

- Kiểm tra xu hướng WoE của từng biến.
- Gộp các nhóm có đặc điểm rủi ro tương đồng.
- Đảm bảo số lượng quan sát đủ lớn.
- Hạn chế các nhóm có WoE biến động bất thường.
- Cân nhắc ý nghĩa nghiệp vụ của từng khoảng.

## 9.3. Multicollinearity

Các biến hành vi theo tháng có thể có tương quan với nhau.

Ví dụ:

- PAY_1 và PAY_2.
- BILL_AMT1 và BILL_AMT2.
- PAY_AMT1 và PAY_AMT2.

**Hướng cải thiện:**

- Xây dựng Correlation Matrix.
- Tính Variance Inflation Factor (VIF).
- Kiểm tra độ ổn định của hệ số hồi quy.
- Xem xét loại bỏ hoặc tái cấu trúc những biến có thông tin trùng lặp.

## 9.4. Model Validation

Mô hình hiện mới được đánh giá trên một lần chia Training và Testing ngẫu nhiên.

**Hướng cải thiện:**

- Cross-validation.
- Out-of-Time Validation.
- Kiểm định trên một bộ dữ liệu độc lập.
- Theo dõi hiệu suất theo từng khoảng thời gian.

Đặc biệt, Out-of-Time Validation rất quan trọng đối với mô hình tín dụng vì cần đánh giá khả năng dự báo trên dữ liệu phát sinh trong tương lai.

## 9.5. Probability Calibration

ROC-AUC, Gini và KS chủ yếu đo lường khả năng phân biệt rủi ro, không đảm bảo xác suất PD được dự báo chính xác.

**Hướng cải thiện:**

- Calibration Curve.
- Brier Score.
- Expected Calibration Error.
- So sánh Predicted PD và Actual Default Rate theo từng nhóm.

Mục tiêu là xác định liệu nhóm khách hàng có PD dự báo 20% có thực sự ghi nhận tỷ lệ vỡ nợ gần 20% trong điều kiện và cửa sổ kết quả tương ứng hay không.

## 9.6. Class Imbalance

Tỷ lệ khách hàng vỡ nợ chiếm khoảng 22,12%.

Mặc dù mức mất cân bằng này chưa quá cực đoan, mô hình vẫn có thể gặp khó khăn khi nhận diện nhóm Bad tại một ngưỡng phân loại nhất định.

**Hướng cải thiện:**

- Đánh giá Precision-Recall Curve.
- Tối ưu Classification Threshold.
- Thử nghiệm Class Weight.
- Phân tích chi phí của False Negative và False Positive.

Không nên áp dụng Oversampling hoặc thay đổi tỷ trọng lớp một cách máy móc vì có thể ảnh hưởng đến khả năng hiệu chỉnh PD.

## 9.7. Population Stability

Dự án chưa đánh giá mức độ thay đổi của phân phối dữ liệu theo thời gian.

**Hướng cải thiện:**

Sử dụng Population Stability Index (PSI) để theo dõi:

- Phân phối của các biến đầu vào.
- Phân phối WoE.
- Phân phối PD.
- Phân phối Credit Score.

PSI có thể hỗ trợ nhận diện Population Drift và xác định khi nào mô hình cần được rà soát hoặc phát triển lại.

## 9.8. Data Quality

Dữ liệu có một số giá trị cần được xem xét thêm:

- EDUCATION có các giá trị 0, 5, 6.
- MARRIAGE có giá trị 0.
- Sau khi loại ID, có 35 dòng trùng lặp.

**Hướng cải thiện:**

Cần rà soát ý nghĩa của các giá trị không nằm trong mô tả thông thường, xác định cách xử lý dữ liệu trùng lặp và đánh giá tác động đến kết quả mô hình.

## 9.9. Fair Lending and Model Governance

Các biến nhân khẩu học như giới tính, độ tuổi, trình độ học vấn và tình trạng hôn nhân cần được xem xét cẩn trọng khi xây dựng mô hình tín dụng.

Việc sử dụng các biến này trong thực tế cần phù hợp với quy định pháp luật, chính sách bảo vệ dữ liệu và nguyên tắc công bằng trong cho vay.

Ngoài ra, mô hình triển khai thực tế cần có quy trình:

- Model Documentation.
- Independent Model Validation.
- Model Approval.
- Performance Monitoring.
- Periodic Model Review.

---

# 10. Kết luận (Conclusion)

Dự án đã xây dựng một quy trình cơ bản để phát triển Behavioral Scorecard, từ việc hiểu bài toán nghiệp vụ, khám phá dữ liệu, tạo đặc trưng, biến đổi WoE, lựa chọn biến bằng IV, xây dựng Logistic Regression cho đến đánh giá mô hình và quy đổi PD thành Credit Score.

Một số kết luận chính:

**1. Repayment Behaviour là nguồn thông tin quan trọng nhất.**

Các biến PAY_1 đến PAY_6 có IV cao nhất, cho thấy lịch sử thanh toán là yếu tố có khả năng phân biệt rủi ro nổi bật trong bộ dữ liệu.

**2. WoE và IV hỗ trợ xây dựng mô hình có khả năng giải thích.**

Các kỹ thuật này giúp biến đổi dữ liệu, đánh giá sức mạnh dự báo và hỗ trợ lựa chọn biến đầu vào.

**3. Logistic Regression cung cấp khả năng ước lượng PD.**

Mô hình đạt ROC-AUC = 0,7646, Gini = 0,5291 và KS = 0,3964 trên tập kiểm tra.

**4. Credit Score giúp chuyển kết quả mô hình thành thông tin có thể sử dụng trong nghiệp vụ.**

Điểm tín dụng cho phép phân nhóm khách hàng theo mức độ rủi ro, từ đó hỗ trợ hoạt động giám sát và quản lý danh mục.

**5. Khả năng phân biệt tốt chưa đồng nghĩa với khả năng triển khai thực tế.**

Mô hình vẫn cần được kiểm định về Calibration, Stability, Data Leakage, Multicollinearity và Out-of-Time Performance trước khi có thể xem xét ứng dụng.

Thông qua dự án này, mục tiêu không chỉ là xây dựng một mô hình Machine Learning có khả năng dự báo vỡ nợ, mà còn hiểu được cách một mô hình Behavioral Scoring có thể hỗ trợ quá trình quản trị rủi ro tín dụng tại ngân hàng.

---

# 11. References

1. Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

2. Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards*. Wiley.

3. Thomas, L. C., Edelman, D. B., & Crook, J. N. (2002). *Credit Scoring and Its Applications*. SIAM.

4. Scikit-learn Documentation – Logistic Regression: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression

5. UCI Machine Learning Repository: https://archive.ics.uci.edu/
