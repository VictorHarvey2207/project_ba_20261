# T023 · So sánh đặc trưng và mục tiêu log

Thí nghiệm dùng 874 hồ sơ development train từ bảng sạch v1.1.0, split v1.0.0. Năm fold dùng chung `KFold(n_splits=5, shuffle=True, random_state=42)` theo thứ tự Id. Mọi cấu hình đều dùng Ridge với alpha 1, cùng bộ đầu vào ứng viên và thang đo USD khi dự báo. Xem kết quả từng fold trong [notebook](../notebooks/04_features.ipynb).

| Cấu hình | MAE USD, mean ± SD | RMSE USD, mean ± SD | MAPE %, mean | R² mean |
|---|---:|---:|---:|---:|
| Giá gốc, giữ mọi đặc trưng ứng viên | 21.622 ± 881 | 41.027 ± 12.176 | 12,46 | 0,673 |
| Giá gốc, lọc biến dư thừa | 21.618 ± 877 | 40.958 ± 12.026 | 12,45 | 0,675 |
| log1p giá, lọc biến dư thừa | 21.305 ± 2.940 | 53.377 ± 40.453 | 11,88 | 0,121 |

`log1p` giảm độ lệch của phân phối giá từ 2,114 xuống 0,208. Sau khi dùng `expm1` để trả dự báo về USD, phương án log giảm cả MAE và MAPE trung bình nhưng làm RMSE tăng mạnh và kém ổn định giữa các fold. Dùng cấu hình lọc biến với giá gốc làm cấu hình tham chiếu cho Module 5 theo tiêu chí RMSE. Notebook giữ cả hai hướng để tiếp tục so sánh mô hình.

VIF được tính sau điền thiếu cho nhóm biến số, gồm intercept và chưa có biến one-hot. Ngưỡng 5 dùng để xem xét các nhóm đã xác định dư thừa. Quyết định được fit trong từng fold. Cả năm fold đều loại bốn cột sau:

| Biến loại | Biểu diễn được giữ |
|---|---|
| `YearBuilt` | `ReferenceYear` và `HouseAge` |
| `YearRemodAdd` | `ReferenceYear` và `YearsSinceRenovation` |
| `TotalBsmtSF` | `TotalFloorArea` và `GrLivArea`; cờ tầng hầm vẫn được giữ |
| `HalfBath` | `TotalBathrooms` và `FullBath` |

Sau lọc, VIF trong nhóm biến số đều hữu hạn ở các fold này. Một số nhóm vẫn có tương quan cao. VIF tối đa của `QualityAreaInteraction` là 36,34, `GrLivArea` là 31,68 và `AmenityScore` là 22,45. Giữ chúng trong phân tích này để Module 5 có thể so sánh đóng góp của các nhóm và dùng regularization phù hợp. Kết quả là so sánh cấu hình trong CV, chưa phải đánh giá cuối kỳ trên test khóa.

Môi trường kiểm chứng dùng Python 3.14, scikit-learn 1.10.0, pandas 3.0.6 và NumPy 2.5.1. Chạy notebook bằng Python có các gói này và kernel Jupyter tương ứng.
