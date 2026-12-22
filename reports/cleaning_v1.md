# Module 3 — Báo cáo làm sạch dữ liệu

Pipeline v1.1.0 chạy với dữ liệu Kaggle khớp manifest, bảng ghép v1.2.0 và split v1.0.0. [Quy tắc](../docs/cleaning_rules.md) mô tả cách xử lý. [Notebook](../notebooks/03_cleaning.ipynb), [audit](../docs/cleaning_audit_log.csv) và [metadata](../data/processed/clean_metadata.json) lưu bằng chứng.

| Kiểm tra | Trước | Sau và quyết định |
|---|---:|---|
| Số hồ sơ | 1.460 | 1.460, gồm 874 train, 187 calibration, 187 test và 212 replay |
| Dòng trùng hoặc cách ly | 0 | 0 trong dữ liệu thực tế. Các ca thử bao phủ dòng trùng cùng khóa, hai khóa khác nhau và khóa giữ lại có nội dung mâu thuẫn. |
| Ô trống `GarageType` trong train | 52 | 0. Đã xác nhận nhà không có gara bằng số xe và diện tích gara. |
| Ô trống `BsmtExposure` trong train | 20 | 1. Giữ thiếu thật ở nhà có tầng hầm. |
| Ô trống `MasVnrType` trong train | 528 | 4. Có 524 dòng xác nhận không ốp, 2 dòng thiếu thật và 2 dòng có token `None` dù diện tích ốp dương. |
| Ô trống `LotFrontage` trong train | 149 | 149. Dành xử lý thống kê cho pipeline trong fold. |
| Năm cải tạo sau năm bán | 1 | 0. Năm cải tạo và hai trường tổng hợp liên quan được để trống ở dòng này. |
| Giao dịch hiếm | 4 diện tích lớn và 37 giá ngoài khoảng IQR mở rộng trên train | Giữ hồ sơ, ghi cờ để review. Trung vị giá train giữ ở 163.700 USD, trung vị diện tích ở 1.454,5 sqft. |

Đã chuẩn hóa **241 nhãn** trong `MSZoning` (10), `BldgType` (126) và `Exterior2nd` (105) trên toàn bộ dữ liệu. `MSSubClass` giữ mã danh nghĩa dưới dạng chuỗi có tiền tố `SC`. [Bảng đổi nhãn](cleaning/label_changes.csv)

![Dữ liệu thiếu trước và sau](figures/clean_01_missing_before_after.png)

![Số nhãn được chuẩn hóa](figures/clean_02_label_standardization.png)

![Giá và diện tích trước và sau](figures/clean_03_outliers_before_after.png)

### Kiểm chứng và bàn giao

- **18/18 test đạt.** Ca kiểm tra mới bao phủ lỗi miền, bảo toàn `Id` và phân vùng, dữ liệu thiếu so với vắng mặt cấu trúc, độ độc lập với nhãn giữ lại và chuẩn hóa trên đầu vào chỉ có các trường được cung cấp.
- Notebook chạy đủ 5 ô code. Hai lần chạy độc lập cho cùng bảng sạch, audit, metadata và các bảng trước/sau. File đầu vào giữ nguyên hash.
- Bảng sạch giữ `partition` và `split_version` để lọc và đối chiếu. Chỉ train có `SalePrice`. Các cột định danh, phân vùng, phiên bản và trường chỉ dùng cho EDA phải được loại khỏi tập predictor. Phần fit imputer, tạo đặc trưng và chọn biến thuộc Module 4.

Nhóm dùng báo cáo và [bảng so sánh số dòng](cleaning/rows_by_partition.csv) để duyệt G1. Quyền truy cập các nhãn gốc được xử lý ở T012.
