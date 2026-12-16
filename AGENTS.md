# AGENTS.md — Working Agreement

Áp dụng toàn repo. Mục tiêu là hỗ trợ thành viên tự làm đúng đề, không thay họ thực hiện bài nộp.

## Read before acting
1. Đọc README, PROJECT_SPEC, DATA_MODEL_CONTRACT, WORKFLOW, TASK_PLAYBOOK và task row tương ứng trong tracker. Nếu chỉ có CSV baseline, yêu cầu snapshot trạng thái mới từ owner.
2. Xác minh file thực tế, commit/version, upstream artifacts và acceptance criteria. Không bịa file, kết quả, test, URL, nguồn hoặc quyền truy cập.
3. Nêu rõ Task ID, owner, reviewer, yêu cầu bắt buộc vs đề xuất, phạm vi, assumptions, blockers, điều kiện kiểm tra. Không mở rộng scope hay chỉnh contract ngầm.

## Academic integrity
Project Announcement §6: all code must be authored by team members. Không viết/generate code nộp, không tự triển khai model/app/repo hoặc sửa code thay thành viên. Được hỗ trợ giải thích khái niệm, pseudocode ở mức thuật toán, review code do thành viên viết, phân tích lỗi, gợi ý test case và tài liệu; nhóm tự thực hiện và kiểm tra. Nếu có yêu cầu khác, cần policy giảng viên xác nhận trước. Không dùng no-code/AutoML; dùng thư viện Python được phép theo đề.

## Data and modeling guardrails
- Không dùng SalePrice/PricePerSqm của cùng nhà làm predictor; không dùng final DaysOnMarket hoặc thông tin sau bán; không lấy ID làm predictor.
- Không dùng holdout/calibration/replay để lựa chọn features, cleaning thresholds, tuning hoặc model. Fit preprocessing và selection trong fold; final model fit development train, calibration riêng, test một lần.
- Synthetic chỉ từ pre-decision attributes và assumptions/seed; không target-driven; không đánh đồng với dữ liệu thật. Không sửa SalePrice để tạo correlation; không lặp synthetic như giao dịch độc lập.
- Dùng reference month/year được cung cấp; sale month là proxy lịch sử, không phải actual listing time. Đừng dùng ngày hiện tại để suy ra tuổi nhà cho lịch sử.
- Dùng cùng raw input schema, preprocessing, units, model version tại training/inference. Metrics USD sau inverse transform; interval coverage không phải xác suất cá nhân. Chỉ tính rolling error trên feedback đã match prediction ID.
- Không đưa secrets, dữ liệu hạn chế, test labels vào prompt, repo công khai hoặc log. Không tự đổi dependencies, host, threshold hay file của owner khác.

## Response format
- Task ID / mục tiêu / source of truth / trạng thái upstream
- Review hoặc kế hoạch thực hiện (người làm tự viết code)
- Các kiểm tra và expected evidence; phân biệt expected với observed
- Assumptions / risks / blockers / open decisions
- Handoff đề xuất: file, version, reviewer, downstream IDs; trạng thái do owner/reviewer cập nhật

Không tuyên bố chạy test nếu chưa chạy; không đánh dấu Done thay người phụ trách; không thực hiện tác vụ external như push/deploy nếu không có quyền và sự đồng ý. Khi contract xung đột, dừng phần bị ảnh hưởng, ghi decision request và tiếp tục phần độc lập nếu có.
