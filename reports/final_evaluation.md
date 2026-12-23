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

## Chẩn đoán residual và so sánh baseline

Lần chạy ban đầu chỉ lưu chỉ số tổng hợp. Lần tái tạo chẩn đoán dùng đúng artifact đã khóa, cùng 187 ID test và cùng hệ số calibration để vẽ biểu đồ. Tất cả chỉ số đã công bố được tái tạo trong sai số số học. Mô hình được giữ nguyên trong quá trình tái tạo.

[Biểu đồ residual](residual_diagnostics.png) gồm giá thực so với giá dự đoán, residual so với giá dự đoán và histogram residual. Hai biểu đồ đầu biểu diễn giá trị trung bình của năm nhóm sắp theo giá dự đoán, mỗi nhóm có 37 hoặc 38 dòng. Histogram hiển thị số đếm theo khoảng. [Bảng theo nhóm giá](residual_by_price_band.csv) ghi số quan sát, MAE và sai số có dấu.

Nhóm giá dự đoán cao nhất có MAE **32.137 USD**, so với **10.983–14.781 USD** ở bốn nhóm còn lại. Giá dự đoán của nhóm cao nhất lớn hơn giá thực trung bình **4.655 USD**. Các giá trị này mô tả mẫu test lịch sử và hữu ích khi trình bày giới hạn theo phân khúc.

| Chỉ số test | XGBoost đã khóa | Baseline trung vị train |
|---|---:|---:|
| MAE | 16.778 USD | 54.646 USD |
| RMSE | 23.417 USD | 77.665 USD |
| MAPE | 9,13% | 29,81% |
| R² | 0,8995 | −0,1058 |

[Baseline test](test_baseline.json) dự đoán bằng trung vị của toàn bộ development train. Baseline cố định được tính trong lần tái tạo bằng chứng để so sánh với mô hình đã chọn.
