# T002 — KPI tree và chi phí định giá

**Trạng thái:** Bản nháp để M2 hoàn thiện và M1 review; chưa phải bằng chứng nghiệm thu. Nhóm cho biết đã trao đổi và thống nhất bằng lời; chưa có biên bản hoặc business brief T001 trong bộ tài liệu local để đối chiếu nội dung cụ thể. Các ngưỡng dưới đây lấy từ thiết kế v0.1 và cần đối chiếu với quyết định của nhóm.

**Owner:** M2 · **Reviewer:** M1 · **Yêu cầu:** R01 · **Downstream:** T008.

## Mục tiêu và phạm vi

Ước tính giá bán lịch sử `SalePrice` bằng USD cho nhà tại Ames dựa trên thông tin có thể dùng tại thời điểm định giá giả lập. Tháng bán được dùng làm proxy lịch sử cho thời điểm tham chiếu, không phải thời điểm đăng tin thực tế. Kết quả không đại diện cho giá thị trường hiện tại và không thay thế thẩm định chuyên nghiệp. Không suy ra hiệu quả kinh doanh thực tế từ các chỉ số mô hình.

## KPI tree

- **Kết quả:** tỷ lệ dự đoán trong khoảng sai số tương đối ±15% so với giá thực tế. Đề xuất mục tiêu ≥80%.
- **Chỉ số giải thích:** MAE, RMSE, MAPE, R²; tỷ lệ dự đoán quá cao hoặc quá thấp hơn 15%; coverage và độ rộng khoảng dự đoán.
- **Chỉ báo vận hành:** tỷ lệ dữ liệu đầu vào thiếu/không hợp lệ, nhóm giá trị chưa từng gặp và drift; các chỉ báo này hỗ trợ điều tra, không tự chứng minh tác động kinh doanh.

Với từng quan sát có giá thực tế `yᵢ > 0`, dự đoán `ŷᵢ` và tổng số quan sát được đánh giá là `n`:

| Chỉ số | Định nghĩa | Đơn vị / đề xuất |
|---|---|---|
| Trong ±15% | Số quan sát có `|ŷᵢ − yᵢ| / yᵢ ≤ 0,15`, chia `n` | %; mục tiêu ≥80% |
| MAE | Trung bình `|ŷᵢ − yᵢ|` | USD; mục tiêu ≤20.000 USD |
| RMSE | Căn bậc hai của trung bình `(ŷᵢ − yᵢ)²` | USD; mục tiêu ≤30.000 USD |
| MAPE | Trung bình `|ŷᵢ − yᵢ| / yᵢ`, nhân 100 | %; mục tiêu ≤12% |
| R² | `1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²` | Không đơn vị; mục tiêu ≥0,85; không xác định nếu mẫu không có biến thiên giá thực tế |
| Quá cao | Tỷ lệ `(ŷᵢ − yᵢ) / yᵢ > 0,15` | % |
| Quá thấp | Tỷ lệ `(ŷᵢ − yᵢ) / yᵢ < −0,15` | % |
| Coverage | Tỷ lệ giá thực tế nằm trong `[cận dưới, cận trên]` | %; mục tiêu coverage biên 90% |
| Độ rộng khoảng | Trung bình `cận trên − cận dưới` | USD |

Đối với metric có phép chia theo giá thực tế, kiểm tra `yᵢ > 0` và ghi rõ số quan sát được tính. Chuyển dự đoán về USD trước khi đo các chỉ số giá. Mục tiêu coverage là trên tập quan sát theo điều kiện của phương pháp; không diễn giải thành xác suất 90% cho từng căn nhà.

## Baseline và cách đánh giá

Baseline là dự đoán bằng **trung vị SalePrice của phần huấn luyện**. Khi cross-validation, tính trung vị mới chỉ từ phần train của từng fold và đánh giá trên validation fold tương ứng. Dùng cùng các fold và metric để so sánh baseline với các mô hình ứng viên. Sau khi chọn mô hình, calibration riêng và đánh giá locked test một lần theo protocol được M4 duyệt; không dùng calibration, test hoặc replay để điều chỉnh feature, ngưỡng làm sạch hay chọn mô hình.

Các mục tiêu trong bảng là **đề xuất thiết kế**, chưa phải yêu cầu đã được xác minh từ bản gốc của giảng viên hoặc kết quả đạt được. M2/M4 cần xác nhận trước final test; nếu không đạt, báo cáo kết quả và hạn chế thay vì điều chỉnh test để làm đẹp số liệu.

## Chi phí over/under mô phỏng

Với mỗi quan sát, định nghĩa chi phí proxy:

`Cᵢ = w_over × max(ŷᵢ − yᵢ, 0) + w_under × max(yᵢ − ŷᵢ, 0)`

Báo cáo trung bình `ΣCᵢ / n` cho ba kịch bản giả định `(w_over, w_under)`:

| Kịch bản | Trọng số | Diễn giải |
|---|---|---|
| Cân bằng | `(1, 1)` | Hai chiều sai số được tính như nhau. |
| Nhạy với overvaluation | `(1,5, 1)` | Sai số dự đoán cao có trọng số lớn hơn. |
| Nhạy với undervaluation | `(1, 1,5)` | Sai số dự đoán thấp có trọng số lớn hơn. |

Trọng số là giả định phân tích độ nhạy; giá trị proxy không phải chi phí thực tế hay mức thiệt hại đã quan sát. Báo cáo đồng thời số mẫu, phiên bản mô hình và tập đánh giá; không suy ra doanh thu, conversion hay thời gian bán.

## Review và bàn giao

- M2 đối chiếu phạm vi và ngưỡng với thống nhất của nhóm và bằng chứng T001; xác định bản tracker chia sẻ hiện hành.
- M4 xác nhận baseline, protocol, ngưỡng và cách diễn giải interval trước final test. M1 review acceptance của T002.
- Bằng chứng **kỳ vọng**: tài liệu được review, quyết định về ngưỡng và evidence/version gắn trong tracker. **Chưa quan sát**: business brief T001, xác nhận review, kết quả baseline hoặc metric.
- Bàn giao cho T008 sau khi owner/reviewer xác nhận; trạng thái tracker do owner/reviewer cập nhật.
