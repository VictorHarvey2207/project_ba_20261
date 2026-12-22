# T024 · Kiểm tra rò rỉ dữ liệu

Kiểm tra dựa trên bảng sạch Module 3 v1.1.0, commit f4f1cda và các kết quả đã lưu trong [notebook Module 4](../notebooks/04_features.ipynb). Bảng sạch chứa 874 dòng train có nhãn và 586 dòng calibration, test hoặc replay đã làm trống nhãn.

| Kiểm soát | Bằng chứng |
|---|---|
| Phạm vi tập huấn luyện | `training_data()` chọn phân vùng train, sắp theo Id và từ chối bảng có nhãn ở phân vùng giữ lại. Không có phép fit trên 586 dòng đó. |
| Chặn predictor có nguy cơ rò rỉ | Danh sách đầu vào rõ ràng loại cột ngoài schema. Kiểm thử thêm Id, SalePrice, PricePerSqm, DaysOnMarket, metadata split và SaleCondition vào đầu vào vẫn cho ma trận như cũ. |
| Thống kê trong fold | Median, bộ mã hóa, scaler và bộ lọc VIF được fit qua cùng một pipeline trên hàng fit của từng fold. Kiểm thử đối chiếu median đúng theo fold và kiểm tra biến đổi validation không thay đổi median hoặc danh mục đã học. |
| Đầu vào để dự đoán | Dữ liệu huấn luyện chuyển sang cùng tên trường và đơn vị với schema dự kiến cho dự đoán. Kiểm thử bao phủ dữ liệu thiếu, danh mục lạ và lỗi thiếu cột. |
| Giá và thời điểm | Test bao phủ diện tích sqft/m², năm sai và trường hợp mốc 1950. `PricePerSqm` có hàm riêng cho train EDA. Dự báo log được chuyển về USD trước khi tính sai số. |

**Kết quả kỹ thuật:** 24/24 test toàn repo đạt, trong đó 6 test cho Module 4. Cả 4 ô code của notebook chạy hoàn tất. Lệnh kiểm tra riêng là `python -m unittest discover -s tests -p test_preprocessing.py -v`. Bộ test toàn repo cần các CSV raw Kaggle như ở Module 3.

**Bàn giao T025:** Dùng `training_data()`, `development_folds()` và `build_regressor()` từ pipeline này để giữ các fold nhất quán. Pipeline đã fit xuất được tên và thứ tự cột bằng `get_feature_names_out()`. Kiểm thử xác nhận tên cột và dự báo giữ nguyên sau khi tải lại mô hình từ joblib. Quyền truy cập nhãn ở bảng ghép nguồn vẫn thuộc T012. T007 cần xác nhận schema trước khi tích hợp API. M4 review T020, T022 và T023, M1 review T021, và M3 review T024 theo tracker.

Nh?n gi? c?a calibration, test v? replay ?? t?ng c? th? truy c?p qua b?ng gh?p c?ng khai. Nh?m kh?ng s? d?ng c?c nh?n n?y ?? ch?n ho?c ?i?u ch?nh m? h?nh.
