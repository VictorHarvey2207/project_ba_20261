# Project specification v0.1

## 1. Business framing
**Business objective:** cung cấp giá tham chiếu nhất quán, giảm nguy cơ over/under-valuation; minh bạch độ bất định. **Analytics objective:** hồi quy SalePrice (USD) của một record nhà ở tại Ames trong bối cảnh lịch sử. **Decision time:** mô phỏng lúc định giá trước giao dịch, biết thuộc tính căn nhà và reference month; Kaggle không có thời điểm listing chính xác nên sale month dùng như proxy, cần nêu limitation. **Users:** seller/agent đưa giá chào, buyer kiểm tra giá tham chiếu, analytics team quyết định review/retrain. Không khẳng định cải thiện conversion, days-to-sale hay doanh thu thật khi chưa có dữ liệu.

KPI Tree (logical): Outcome = share(|pred-actual|/actual ≤ 15%). Driver metrics: MAE/RMSE/MAPE/R², severe over/under share, interval coverage/width; leading indicators: missing/invalid inputs, feature drift, unseen category. Baseline = median predictor fit trên training; mục tiêu dự kiến trong README, do M2/M4 duyệt trước final test. Under/over risk = share signed relative error < -15% hoặc > 15%. Business cost proxy: average [w_over × max(pred-actual,0) + w_under × max(actual-pred,0)], weights (1,1), (1.5,1), (1,1.5), không phải chi phí thật.

## 2. Scope và yêu cầu chức năng
| ID | Priority | Requirement | Acceptance |
|---|---|---|---|
| FR01 | Must | Nhập thuộc tính nhà và contextual fields | Form theo schema; rõ đơn vị, reference period, synthetic labels; không hỏi SalePrice |
| FR02 | Must | Validate và dự đoán | Input invalid trả lỗi rõ; cùng input/model cho kết quả ổn định |
| FR03 | Must | Trả giá USD và interval | Cận hợp lệ, mức coverage mục tiêu và model version; không quảng cáo bảo đảm |
| FR04 | Must | FastAPI hoặc Flask API, Streamlit và cloud free tier | Public live links tested từ môi trường khác, UI thực sự gọi API |
| FR05 | Must | Log request/prediction; feedback match ID | Lưu inputs + timestamp + version, nhãn xuất hiện sau dự đoán |
| FR06 | Must | Drift, rolling RMSE/MAE, retraining triggers | Batch có/không drift, delayed labels; report tính động, no labels = N/A |
| FR07 | Should | Market Insights | Biểu đồ giá theo neighborhood/type/age; sample size; lịch sử + synthetic label |
| FR08 | Should | Pricing Advisory | Asking price so với interval; cảnh báo không phải tối ưu giá |
| FR09 | Should | Feature importance | Global importance từ validation, phân biệt correlation với causality |
| FR10 | Could | What-if/SHAP/batch export | Chỉ làm sau Must; không diễn giải causal impact |

NFR: tái lập (seed, dependency versions, split manifest, commit), validation và xử lý unknown, training/inference parity, data lineage, không lưu secrets/PII, readable docs, health check, test live link, cloud resource phù hợp. Monitoring có thể notebook/Evidently report; không bắt buộc page dashboard. API feedback endpoint tùy chọn nếu có CSV delayed labels đúng ID. Không yêu cầu xác thực user, marketplace, payment, scraper, current valuation, realtime market integration hay auto-retraining.

## 3. Module deliverables và gates
| Module | Công việc / kỹ thuật | Deliverables kiểm tra |
|---|---|---|
| 1 | Business problem + stakeholder + KPI/cost; Kaggle, Python synthetic 7 fields; dictionary đủ name/type/unit/range/logic; join QC | business brief, assumptions, generator, dictionary, merged table, split manifest |
| 2 | Distribution, descriptive stats, outliers/missingness, price vs size/amenities, neighborhood/type/age, correlation, collinearity; ghi business implications và sample counts | EDA notebook, quality scorecard, figures, insight log |
| 3 | Missing vs structural absence, duplicates, categories, year/area validation, outliers business reason; raw immutable; trước/sau | rules, cleaning notebook/scripts, audit log, processed data |
| 4 | Age, remodel, area, bathrooms, flags, amenity score, price/m² chỉ EDA; encoding, scaling, log target comparison; VIF/selection | feature dictionary, pipeline, leakage matrix, selection report |
| 5 | Median baseline, Linear/Ridge/Lasso, RF, XGBoost hoặc LightGBM; CV 5-fold, MAE/RMSE/MAPE/R² USD; residuals và segment errors; interval; synthetic ablation | CV comparison, calibration, locked test, model card, artifact + metadata |
| 6 | FastAPI/Flask + Streamlit; validate, return estimate/range; deploy free tier | API contract, smoke tests, actual links, README runbook |
| 7 | Training reference vs incoming data; log predictions, delayed labels; rolling metrics, alerts | logs, replay batches, drift/error report, retraining policy |
| 8 | Interpret insights & limitations, price strategy, key drivers; report PDF, PPTX, live/recorded demo | final report/slides/demo + requirement evidence |

G0: scope/roles/assumptions/split contract approved. G1 end W3: dataset + dictionary + EDA + cleaning evidence; holdouts frozen. G2 end W5: selection, calibration and final test documented; model bundle validated. G3 end W7: API/UI live and monitoring functional. G4 end W8: all Must tasks reviewed, report/deck/demo and GitHub evidence. Actual dates pending instructor. See tracker for exact task IDs and gates.

## 4. Evaluation design
Use `train.csv` with labels for internal splits; Kaggle `test.csv` no SalePrice, optional prediction only. Compare all candidate regressors on same folds. Fit imputation/encoding/scaling/selection inside folds; log target invert to USD; baseline must use training-only median. Report CV mean/std, chosen model criterion (RMSE primary, MAE/MAPE, bias/cost and simplicity secondary), final test once. Ablation on same CV folds: A real features only vs B + synthetic eligible context vs C + engineered features; isolate contributions and limitations. No optimization on final test; if performance insufficient, diagnose on training/CV and state that any new test must be separately reserved/obtained.

Residual e=actual-pred; plot actual vs predicted, residual vs predicted, histogram, by neighborhood/type/price bin; report n and mean signed error, MAE. Evaluate prediction interval coverage and width; use split conformal quantile per contract. No guaranteed individual 90% probability.

## 5. Final report outline
Executive summary; business/KPI/scope; data and synthetic assumptions; EDA and data quality; cleaning audit; features and leakage prevention; CV/model comparison; residuals/interval; deployment links & test evidence; monitoring and alerts; pricing recommendation, limitations/future work; appendix with dictionary, decisions and task evidence. No hypothetical numbers labeled as observed.

## 6. Sources and decisions
Required: Project Announcement pp.1–4, §1–7. Lecture references: week 2 CRISP-DM; week 3 KPI Tree; Ch3 §3.1–3.2; Ch4 §4.1–4.3; Ch5 §5.1. Design choices (name, thresholds, split, features, conformal, monitoring, task estimate) are proposals, not instructor mandates. Confirm AI policy, actual dates, deployment host/quota and group names before committing.
