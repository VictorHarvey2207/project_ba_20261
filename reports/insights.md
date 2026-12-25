# Phân tích thị trường và yếu tố ảnh hưởng giá

Chạy lại: `python -m src.insights`. Chỉ dùng 874 căn của tập huấn luyện (Ames, Iowa, 2006-2010). Số liệu ở `reports/insights/`.

## 1. Giá theo nhóm

| Nhóm | Cao | Thấp |
|---|---|---|
| Khu vực (giá trung vị) | Northridge Heights 309.000 USD (45 căn), Northridge 306.000 USD (22 căn) | Meadow Village 92.000 USD (9 căn), Iowa DOT and Rail Road 104.750 USD (22 căn) |
| Tuổi nhà khi bán | 0-5 năm: 220.000 USD (205 căn) | Trên 60 năm: 124.000 USD (185 căn) |
| Loại nhà | Townhouse đầu hồi: 171.900 USD (75 căn) | Chuyển đổi hai hộ: 127.500 USD (19 căn) |

Nhà một hộ chiếm 730/874 căn, nên so sánh giữa các loại nhà dựa trên mẫu nhỏ.

## 2. Yếu tố mô hình dựa vào nhiều nhất

Mức tăng RMSE khi xáo trộn từng đầu vào (permutation importance, trung bình 5 fold):

| Đầu vào | RMSE tăng thêm (USD) |
|---|---|
| Diện tích ở (`GrLivArea`) | 22.000 |
| Chất lượng tổng thể (`OverallQual`) | 16.495 |
| Diện tích hầm (`TotalBsmtSF`) | 6.367 |
| Năm xây (`YearBuilt`) | 5.933 |
| Năm cải tạo (`YearRemodAdd`) | 5.202 |

Các biến mô phỏng đóng góp nhỏ (lớn nhất là khoảng cách đến trạm xe, khoảng 1.200 USD). Giá trị âm nhỏ nên hiểu là nhiễu, không phải tác động.

Đây là mức mô hình **sử dụng** một biến, không phải quan hệ nhân quả. Các biến liên quan nhau (khu vực, tuổi, chất lượng) chia nhau mức quan trọng.

## 3. Đề xuất định giá khi đăng tin

1. Dùng giá ước tính và khoảng giá làm mốc tham chiếu; tin có giá chào ngoài khoảng thì xem lại.
2. Thu thập chính xác diện tích và đánh giá chất lượng, vì đây là hai đầu vào ảnh hưởng nhiều nhất.
3. So sánh trong cùng khu vực, vì giá trung vị giữa các khu chênh nhau hơn ba lần.
4. Khoảng giá rộng cố định khoảng ±43.200 USD, nên với nhà giá thấp cần thêm thẩm định của người môi giới.

## 4. Hạn chế

- Dữ liệu 2006-2010 của một thành phố, không phản ánh thị trường hiện tại.
- Khoảng cách, lịch sử cải tạo và lãi suất là dữ liệu mô phỏng.
- Khu vực có rất ít căn (ví dụ Bluestem: 2 căn) thì giá trung vị không đáng tin.
