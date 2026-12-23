# T032 — Đánh giá test khóa

Test 187 dòng, mô hình XGBoost v1.0.0 và split v1.0.0. Mô hình và lựa chọn được khóa tại commit `66c526c20d87023bf369f5fe0dbe150d3d7cc038`. Dự đoán được chặn dưới tại 0 trước khi tính metric và interval.

| Chỉ số | Kết quả |
|---|---:|
| MAE | 16.777,63 USD |
| RMSE | 23.417,19 USD |
| MAPE | 9,13% |
| R² | 0,8995 |
| Sai số tương đối trong ±15% | 81,28% |
| Định giá cao hơn 15% | 11,23% |
| Định giá thấp hơn 15% | 7,49% |
| Coverage | 93,58% |
| Độ rộng khoảng trung bình | 86.404,24 USD |
| Residual trung bình, actual − prediction | 327,02 USD |
| Chi phí proxy w_over=1,5; w_under=1 | 20.890,29 |
| Chi phí proxy w_over=1; w_under=1,5 | 21.053,80 |

Những con số trên đạt các ngưỡng đề xuất trong README trên mẫu test này. Chúng không phải bảo đảm cho từng căn nhà hay dữ liệu tương lai. Chi phí là proxy giả định. Coverage có điều kiện exchangeability và có thể thay đổi khi dữ liệu dịch chuyển.

[File tổng hợp](final_evaluation.json) ghi thêm sai số trung bình và MAE theo neighborhood và loại nhà, chỉ hiển thị nhóm có ít nhất 5 quan sát. Nhãn test đã từng công khai qua bảng ghép, nên tính độc lập cần được diễn giải cùng lịch sử truy cập.

Lần chạy test duy nhất đã lưu metric tổng hợp nhưng chưa lưu residual hoặc dự đoán theo dòng. Vì vậy chưa thể tạo biểu đồ residual từ lần chạy đó. Cần quyết định với nhóm cách bổ sung evidence trước khi coi T032 và gate G2 hoàn tất. Không chạy lại test tùy tiện hay điều chỉnh mô hình dựa vào kết quả này.
