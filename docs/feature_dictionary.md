# T020 và T021 · Từ điển đặc trưng

Module 4 lấy bảng sạch v1.1.0 từ Module 3 và dùng danh sách trường đầu vào của [data contract](DATA_MODEL_CONTRACT.md). T007 chưa có hợp đồng API được duyệt trong repo. Bảng này mô tả schema cho pipeline và chưa phải schema triển khai cuối cùng.

| Trường đầu vào | Đơn vị hoặc kiểu | Thời điểm biết |
|---|---|---|
| `Neighborhood`, `BldgType` | Phân loại | Khi định giá |
| `GrLivArea`, `LotArea`, `TotalBsmtSF` | sqft | Khi định giá. Giao diện quy đổi m² sang sqft một lần nếu cần. |
| `OverallQual`, `OverallCond` | Điểm nguyên 1–10 | Khi định giá |
| `YearBuilt`, `YearRemodAdd` | Năm | Năm xây và năm sửa đã ghi nhận trước hoặc tại mốc tham chiếu |
| `BedroomAbvGr`, `FullBath`, `HalfBath`, `GarageCars` | Số đếm nguyên | Khi định giá |
| `ReferenceYear`, `ReferenceMonth` | Năm và tháng 1–12 | Mốc tham chiếu do bên gọi cung cấp. Trong Ames, `YrSold` và `MoSold` chỉ được dùng để tạo mốc lịch sử thay thế. |
| `DistanceToSchool`, `DistanceToHospital`, `DistanceToTransit` | km | Giá trị giả lập theo kịch bản, có sẵn trước dự đoán |
| `RenovationCount`, `RenovationLevel` | Số đếm, phân loại | Ngữ cảnh giả lập dựa trên dữ liệu sửa nhà trước mốc tham chiếu. `Absent` biểu thị không có cải tạo theo nguồn. |
| `LocalInterestRate` | Phần trăm mỗi năm, ví dụ 5,5 là 5,5% | Lãi suất giả lập của tháng trước mốc tham chiếu |

Các trường được truyền theo tên. Trường có dữ liệu thiếu có thể nhận giá trị null để pipeline điền theo train fold. `historical_inputs()` chuyển hai cột thời gian của Ames trước khi chiếu về schema. Bên dự đoán gọi pipeline với `ReferenceYear` và `ReferenceMonth`. Danh mục lạ được encoder xử lý bằng vector toàn 0 trong nhóm tương ứng.

| Đặc trưng tạo mới | Công thức hoặc điều kiện |
|---|---|
| `HouseAge` | `ReferenceYear − YearBuilt`, tính theo năm |
| `YearsSinceRenovation` | `ReferenceYear − YearRemodAdd`, tính theo năm |
| `IsRenovated` | 1 nếu năm sửa hợp lệ muộn hơn năm xây, 0 nếu bằng nhau |
| `TotalFloorArea` | `GrLivArea + TotalBsmtSF`, sqft |
| `TotalBathrooms` | `FullBath + 0.5 × HalfBath`, dựa trên phòng tắm trên mặt đất |
| `HasGarage`, `HasBasement` | `GarageCars > 0` và `TotalBsmtSF > 0`. Số đo thiếu cho ra giá trị thiếu. |
| `AmenityScore` | `100 × (0.4/(1 + d_school) + 0.3/(1 + d_hospital) + 0.3/(1 + d_transit))` với mỗi khoảng cách đo bằng km rồi chia cho 1 km |
| `QualityAreaInteraction` | `OverallQual × GrLivArea` |

Năm xây sau năm tham chiếu hoặc năm sửa ngoài khoảng hợp lệ thành giá trị thiếu. Hồ sơ xây trước 1950 với mốc sửa 1950 của Ames giữ tuổi nhà, còn thời gian từ lần sửa và cờ sửa nhà được xem là chưa biết. Năm sửa sai làm mất hiệu lực của hai trường ngữ cảnh cải tạo dẫn xuất.

| Trường bị loại khỏi bộ dự báo | Lý do |
|---|---|
| `SalePrice` | Nhãn giá bán USD |
| `PricePerSqm` | Phụ thuộc trực tiếp vào nhãn. Chỉ tính EDA trên train bằng `SalePrice / (GrLivArea × 0.09290304)`. |
| `DaysOnMarket`, `SaleType`, `SaleCondition` | Ngữ cảnh hoàn tất giao dịch hoặc thông tin có nguy cơ xuất hiện sau thời điểm định giá |
| `Id`, `partition`, `split_version`, `YrSold`, `MoSold` | Định danh, metadata hoặc trường nguồn được chuyển thành mốc tham chiếu |
| Mọi trường ngoài danh sách trên | Để mở cho vòng đánh giá sau khi xác minh tính khả dụng tại thời điểm dự đoán |

[Notebook Module 4](../notebooks/04_features.ipynb) có bảng thống kê đặc trưng và kết quả tính `PricePerSqm` trong phần EDA.
