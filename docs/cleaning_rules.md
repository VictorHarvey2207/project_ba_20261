# Quy tắc làm sạch Module 3 (v1.1.0)

Nguồn yêu cầu là Project Announcement §3 và bài giảng Chapter 4 §4.2. Pipeline đọc `merged_data.csv` và `split_manifest.csv` theo `Id`. Khi có `data/raw/train.csv`, pipeline xác nhận SHA-256 với metadata của generator rồi đọc token gốc ở các cột phân loại cần đối chiếu.

| Quy tắc | Xử lý |
|---|---|
| CL01 · Dữ liệu thiếu | Gán `Absent` khi số đo đi kèm xác nhận nhà không có đặc điểm đó. Nếu số đo mâu thuẫn với mô tả thì gắn cờ. Giữ `GarageYrBlt` trống khi không có gara. Đổi `RenovationLevel` từ `None` sang `Absent` khi số lần cải tạo bằng 0. |
| CL02 · Token nguồn | Dùng token `NA` gốc để xác nhận vắng mặt ở `Alley`, `Fence`, `MiscFeature`. Với `MasVnrType`, chỉ gán `Absent` khi token gốc là `None` và diện tích ốp bằng 0. Giữ ô thiếu thật và ghi riêng trường hợp loại ốp mâu thuẫn với diện tích. Khi chưa có raw, giữ ô chưa xác minh trống để xử lý sau. |
| CL03 · Dòng trùng | Gộp bản sao hoàn toàn của cùng `Id`. Khóa trùng có nội dung khác nhau được cách ly ở train. Nếu cùng `Id` giữ lại có nội dung khác nhau, dừng và yêu cầu đối chiếu nguồn. Hai `Id` khác nhau vẫn được giữ khi giống thuộc tính. |
| CL04 · Nhãn phân loại | Bỏ khoảng trắng. Chuẩn hóa mã đã đối chiếu cho `MSZoning`, `BldgType`, `Exterior2nd`. Dùng `Unknown` cho loại nhà chưa nhận dạng. Chuyển mã danh nghĩa `MSSubClass` sang chuỗi có tiền tố `SC` để CSV không đọc thành số liên tục. |
| CL05 · Lỗi miền và thời gian | Để trống số đo không hợp lệ và giữ hồ sơ. Chỉ cách ly dòng train có nhãn giá thiếu, không phải số hữu hạn hoặc không dương. Năm xây hoặc năm sửa sai làm trống các biến tổng hợp phụ thuộc. Giữ quy ước năm 1950 đã ghi trong từ điển. |
| CL06 · Ngoại lai | Gắn cờ diện tích trên 4.000 sqft hoặc giá nằm ngoài khoảng IQR mở rộng trên train. Giữ các giao dịch hợp lệ khi chưa có bằng chứng lỗi. Các ngưỡng này chỉ dùng để quan sát trong báo cáo. |

Giá train giữ nguyên theo khóa. `SalePrice` ở calibration, test và replay để trống trong đầu ra và không tham gia quyết định làm sạch. Các phân vùng giữ nguyên theo manifest. T012 quản lý quyền truy cập nhãn nguồn. Phần thống kê để điền thiếu, mã hóa, scale và chọn biến được fit trong train fold ở giai đoạn tiếp theo.

Từ thư mục repo, chạy `python src/clean_data.py` để tạo bảng sạch, audit, metadata và các bảng so sánh. Chạy `python -m unittest discover -s tests -v` để kiểm tra. [Notebook](../notebooks/03_cleaning.ipynb) tái lập biểu đồ và [báo cáo](../reports/cleaning_v1.md) ghi kết quả nghiệm thu.
