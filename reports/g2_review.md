# T033 — Gate G2

Pipeline XGBoost, metadata, lựa chọn CV, calibration, test và chẩn đoán residual đã có bằng chứng kỹ thuật. Pipeline và calibration cùng model version và SHA-256. Bảng test khóa có 187 dòng. Các chỉ số đạt ngưỡng đề xuất trên mẫu kiểm tra này.

Lần tái tạo chẩn đoán từ cùng artifact đã khóa khớp toàn bộ chỉ số test đã lưu. Báo cáo có thêm biểu đồ residual theo nhóm, so sánh baseline trung vị và phân tích sai số theo mức giá. Nhãn test từng có thể truy cập ở bảng ghép nguồn. Mô hình phù hợp cho định giá lịch sử Ames trong phạm vi của dự án.

G2 sẵn sàng để reviewer kiểm tra theo tracker. [Báo cáo test](final_evaluation.md) · [Model card](../docs/model_card.md) · [Báo cáo chọn mô hình](../docs/model_selection.md).
