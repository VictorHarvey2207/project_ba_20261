# HomeValue Analytics — House Price Prediction

**Intro to Business Analytics | Nhóm 5 thành viên | Project blueprint v0.1**

> Phần dưới là bộ thiết kế và điều phối dự án. Mọi kết quả số, URL deploy và trạng thái thực nghiệm phải do nhóm xác minh. Tất cả code nộp phải do thành viên tự viết theo Project Announcement §6; agent chỉ hỗ trợ học, lập kế hoạch, review, giải thích lỗi và gợi ý test, không tự tạo code nộp thay nhóm. Hỏi giảng viên trước nếu muốn dùng agent để sinh/chỉnh code.

## Bản demo

- Giao diện: https://projectba20261-hpl8mddzujoq4tw5k5rkzf.streamlit.app/
- API: https://ames-house-price-api-auvb.onrender.com/docs (gói miễn phí, lần gọi đầu có thể chậm)
- Báo cáo giám sát: [reports/monitoring_report.md](reports/monitoring_report.md)
- Phân tích thị trường và yếu tố giá: [reports/insights.md](reports/insights.md)
- Ảnh demo: [reports/figures/demo](reports/figures/demo/README.md)

## 1. Mục tiêu và phạm vi

Nhóm đóng vai trò Valuation Analytics của nền tảng đăng tin bất động sản tại Ames, Iowa. Dự đoán **giá bán giao dịch lịch sử (SalePrice, USD)** từ thuộc tính nhà, vị trí, tình trạng và ngữ cảnh mô phỏng; trả về giá ước tính và prediction interval. Người bán, người mua, môi giới dùng kết quả tham chiếu; nhóm analytics dùng monitoring để kiểm tra drift và hiệu năng. Không định giá thị trường 2026, không thay thế thẩm định pháp lý, không xây sàn giao dịch, không login/payment/chat, không scraping và không dự báo giá ở Việt Nam.

Business question: Given a property's characteristics and location, what is its estimated market price, and how confident is that estimate?

**Success criteria:** Hoàn thành đủ 8 module, đáp ứng tất cả yêu cầu của thầy, có API + Streamlit truy cập được, monitoring tính từ dữ liệu chứ không hard-code, kết quả có thể tái lập. Các ngưỡng kỹ thuật là đề xuất: tỷ lệ dự đoán trong ±15% ≥80%, MAPE ≤12%, MAE ≤20,000 USD, RMSE ≤30,000 USD, R² ≥0.85, coverage mục tiêu 90%. Đo baseline trước, ghi nhận việc không đạt; không thay test set hoặc mục tiêu để làm đẹp kết quả. Chi tiết trong `docs/PROJECT_SPEC.md`.

## 2. Bản đồ tài liệu và nguồn sự thật

| File | Dùng để làm gì |
|---|---|
| `README.md` | Điểm bắt đầu: mục tiêu, cấu trúc, quy trình và cách vận hành |
| `AGENTS.md` | Quy tắc bắt buộc khi agent đọc/đánh giá tài liệu hoặc code |
| `docs/PROJECT_SPEC.md` | Business, scope, chức năng, 8 module và tiêu chí nghiệm thu |
| `docs/DATA_MODEL_CONTRACT.md` | Schema, synthetic logic, split, feature, API và monitoring contracts |
| `docs/WORKFLOW.md` | CRISP-DM, handoff, gate, Git workflow, test và demo |
| `docs/TASK_PLAYBOOK.md` | Cách đọc downstream tasks, mẫu giao task cho agent, mẫu bàn giao |
| `Project_Tracker.xlsx` | Nguồn chính thức về owner, dependency, status, evidence, gate; cập nhật tại một bản chia sẻ |
| `docs/task_baseline.csv` | Snapshot task IDs, dependency và acceptance criteria để agent đọc máy; không dùng làm nguồn trạng thái hiện hành |

Thứ tự ưu tiên khi xung đột: PDF thầy > quyết định đã được duyệt và ghi trong tracker > contract/spec > README > agent output. Không tự sửa yêu cầu của thầy. Khi thay đổi schema, split, KPI, API hoặc scope, ghi Decision ID, impact, người duyệt, rồi cập nhật đồng bộ docs và tracker. PDF của thầy giữ riêng hoặc thêm vào repo nếu được phép; không phát tán tài liệu lớp trái phép.

## 3. Yêu cầu giảng viên (traceability)

| Module | Phạm vi bắt buộc | Evidence đích |
|---|---|---|
| 1 | Business KPIs, chi phí over/under, Kaggle + Python synthetic context, dictionary | Business brief, generator, dictionary, merge QC |
| 2 | Distribution, outlier, correlation, location/type/age, amenity plots, collinearity | EDA notebook + insight log |
| 3 | Missing, duplicate, inconsistent categories, outliers, before/after | Clean rules, audit log |
| 4 | Derived features, encode/scale/log, selection, VIF | Pipeline + feature report |
| 5 | Linear/Ridge/Lasso, RF, XGBoost hoặc LightGBM; 4 metrics, k-fold, residuals | CV, final test, model card |
| 6 | API FastAPI/Flask + Streamlit + price range + cloud live link | API, app, links, smoke tests |
| 7 | Drift, rolling RMSE/MAE, dashboard/report, triggers | Replay + prediction logs, monitoring report |
| 8 | Pricing strategy, key drivers, limitations, final PDF/PPTX, live/recorded demo | Report, slides, demo |

Nguồn: Project Announcement trang 1–4. Bài giảng liên quan: CRISP-DM §2.1; KPI Tree §2.3; EDA §3.2; Data Quality/Cleansing/Transformation §4.1–4.3; Feature Engineering §5.1; Types of Analytics. Không bắt buộc áp dụng RFM vì grain là bất động sản/giao dịch, không phải khách hàng mua lặp lại.

## 4. Kiến trúc

```mermaid
flowchart TD
 A[Kaggle train.csv] --> C[Data integration and split manifest]
 B[Python synthetic context] --> C
 C --> D[Train-only EDA and cleaning rules]
 D --> E[Feature pipeline and CV]
 E --> F[Model selection]
 F --> G[Calibration and locked test]
 G --> H[Versioned model artifact]
 H --> I[FastAPI]
 J[Streamlit form] --> I
 I --> K[Estimate and prediction interval]
 I --> L[Prediction logs]
 M[Reserved historical replay + delayed labels] --> L
 L --> N[Drift and rolling error report]
 N --> O[Review or retraining proposal]
```

Model training không được gọi từ API mỗi lần predict. Inference tải pipeline đã fit; dùng chung schema và preprocessing. Monitoring tách training reference, prediction logs và feedback có nhãn. Historical replay ghi rõ là mô phỏng, không phải traffic hoặc sales mới thật.

## 5. Phân công và tiến độ

| ID | Vai trò | Trách nhiệm chính |
|---|---|---|
| M1 | Data Engineer | Module 1,3; generation, join, dictionary, quality |
| M2 | Business & Data Analyst / điều phối | Module 1,2,8; KPI, EDA, insight, scope/report |
| M3 | ML Modeling | Module 4,5; preprocessing, feature, training |
| M4 | ML Evaluation | Module 5,7; split, evaluation, calibration, model gate |
| M5 | MLOps | Module 6,7; API, UI, deployment, logging, monitoring |

Tên thành viên chưa được cung cấp: điền trong sheet Members. Kế hoạch 8 tuần tính tương đối, không giả định ngày nộp. W1 business/data; W2 EDA; W3 cleaning (gate G1); W4 feature; W5 model (G2); W6 deployment; W7 monitoring (G3); W8 report/demo (G4). M4 và M5 chuẩn bị split/API từ W1, không chờ tới tuần chuyên môn.

## 6. Cấu trúc repo mục tiêu

```text
house-price-prediction/
  README.md
  AGENTS.md
  Project_Tracker.xlsx
  docs/                       # bộ tài liệu thiết kế này + evidence
  data/raw/                   # dữ liệu gốc immutable, không commit nếu không được phép
  data/synthetic/             # context có seed, provenance
  data/processed/             # split manifest, analysis-ready data
  data/monitoring/            # replay, log, feedback
  notebooks/                  # 01_generation, 02_eda, 03_cleaning, 04_features,
                              # 05_training, 06_evaluation, 07_monitoring
  src/                        # generate_synthetic.py, clean_data.py, preprocessing.py,
                              # feature_engineering.py, train.py, evaluate.py, monitor.py
  models/                     # pipeline.joblib, interval_calibration.json, metadata.json
  api/                        # main.py, schemas.py
  app/                        # Home.py, pages/ (optional Insights, Monitoring)
  tests/                      # quality, preprocessing, API, monitoring
  reports/                    # figures, evaluation, monitoring, final_report.pdf, slides.pptx
  requirements.txt            # nhóm tự viết và pin version sau khi test
  .gitignore                  # secrets, venv, local logs, restricted data
```

Các đường dẫn trên là **đích dự kiến**; bộ kit chỉ cung cấp tài liệu và tracker, không cung cấp source code/model hoặc dataset. Không ghi file chưa tồn tại là hoàn thành.

## 7. Setup & vận hành (sau khi nhóm tự triển khai code)

1. Tạo repo riêng, cấu hình quyền và clone. Thêm kit, thống nhất branch `main` được bảo vệ; mỗi task dùng branch `task/<ID>-short-name`.
2. Tải dataset từ https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data theo điều khoản; đặt raw files ở `data/raw/`; ghi hash, schema, số dòng, thời gian và nguồn. Không commit raw nếu chưa xác minh quyền.
3. Tạo virtual environment Python (phiên bản do nhóm chọn và kiểm chứng), cài dependency từ `requirements.txt` do nhóm viết. Gợi ý stack: pandas, numpy, scikit-learn, XGBoost hoặc LightGBM, scipy/statsmodels, joblib, FastAPI, Streamlit, pytest, plotting; Evidently tùy chọn.
4. Chạy generation, validation và split manifest trước mọi fit; khám phá/train trên development partition; chạy CV, chọn model, calibration rồi locked test. Dùng seed 42 là mặc định đề xuất; ghi môi trường, commit và model version.
5. Chạy test, API và Streamlit local, xác minh cùng payload trả kết quả nhất quán; sau đó deploy free tier. Chỉ công bố link đã test. Kiểm tra hạn mức cloud ở thời điểm thực hiện; không giả định filesystem cloud bền vững.
6. Chạy replay riêng qua API, lưu predictions trước khi reveal actual labels, tạo báo cáo drift và rolling error. Nếu không có lưu trữ bền vững, export log ra tệp được quản lý; không tuyên bố monitoring production real-time.
7. Hoàn thiện PDF/PPTX và demo; gắn bằng chứng (commit/path/link) cho từng requirement.

Ví dụ lệnh dự kiến sau khi nhóm tạo file tương ứng: `python -m pytest`, `uvicorn api.main:app --host 0.0.0.0 --port 8000`, `streamlit run app/Home.py`. Chúng chưa thể chạy trên bộ kit chỉ chứa tài liệu.

## 8. Quy tắc giao task cho agent

Mỗi lần chỉ giao một Task ID; gửi `AGENTS.md`, contract liên quan, row task hiện hành, upstream evidence và file thực tế. Agent phải đọc trước, nêu assumptions/blockers, đề xuất bước làm và test; người thực hiện tự viết code. Không gửi raw dữ liệu hạn chế, secrets hoặc locked test labels. Không để agent tự đánh dấu Done, tự thay split, tự cập nhật dependency hay commit code. Reviewer khác owner kiểm tra acceptance trước Done. Chi tiết ở `docs/TASK_PLAYBOOK.md`.

## 9. Definition of Done chung

- Task có owner, reviewer khác owner, upstream Done hoặc ngoại lệ đã duyệt, phạm vi rõ.
- Deliverable tồn tại; có evidence link/commit + lệnh chạy, kết quả test, phiên bản dữ liệu/model.
- Không leakage, không số liệu bịa, không synthetic claim như dữ liệu thật; không dùng AutoML/no-code; thành viên tự viết code và giải thích được.
- Reviewer xác nhận acceptance criteria; cập nhật workbook và log quyết định khi có thay đổi.
- Gate không được coi đạt chỉ vì phần trăm tiến độ cao; các task bắt buộc phải đạt và evidence kiểm chứng.

## 10. Các điểm chờ nhóm chốt

Scope MVP, tên thành viên, lịch thật, policy sử dụng AI với giảng viên, input schema, cách chia tập, ngưỡng KPI/monitoring, host và storage. Tất cả là thiết kế đề xuất; chưa có model, metrics, dữ liệu synthetic hay live link thực tế. Khi đạt gate G2 nhưng KPI chưa đạt, ghi hạn chế, điều tra và xin duyệt demo nghiên cứu thay vì tuyên bố model sẵn sàng kinh doanh.
