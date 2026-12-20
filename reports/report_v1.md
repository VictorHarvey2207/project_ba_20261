# Báo cáo Module 1 — Business Understanding, Synthetic Data Generation & Data Dictionary

- **Dự án:** House Price Prediction for a Real Estate Listing Platform (*HomeValue Analytics*)
- **Phiên bản báo cáo:** `v1.3` (đã đồng bộ ngưỡng KPI theo `docs/kpi_cost.md` và nâng cấp generator lên `v1.2.0`: per-row deterministic seed theo `(seed, Id)`, log đủ 3 lỗi thời gian, công thức `DaysOnMarket`/`HouseAge` đầy đủ và quy tắc fallback `Neighborhood` lúc deploy)
- **Phạm vi lịch sử:** Giao dịch nhà ở tại Ames, Iowa (giai đoạn `2006-01` đến `2010-07`, đơn vị `USD`)
- **Tài liệu chuẩn tham chiếu:** `docs/RealEstate_House_Price_Prediction_Project_Announcement.pdf`, `docs/PROJECT_SPEC.md`, `docs/DATA_MODEL_CONTRACT.md`, `docs/kpi_cost.md`

---

## 1. Business & Decision Framing (Đóng khung Bài toán & Quyết định)

**Câu hỏi nghiệp vụ trọng tâm:**
> *"Với các đặc điểm cấu trúc, vị trí và bối cảnh thị trường của một bất động sản, giá thị trường ước tính là bao nhiêu và độ tin cậy của ước tính đó như thế nào?"*

### 1.1 Khung đóng gói 6 thành phần

| Thành phần | Định nghĩa cho dự án House Price Prediction |
|---|---|
| **Đơn vị phân tích (Unit / Grain)** | Từng hồ sơ bất động sản/giao dịch riêng lẻ (`1 row = 1 property record` theo khóa `Id`) tại thời điểm định giá giả lập trước giao dịch. |
| **Biến mục tiêu (Target / Label)** | Giá bán lịch sử thực tế (`SalePrice`, đơn vị: `USD`), đi kèm khoảng dự đoán (`[Lower, Upper]` với mục tiêu coverage biên `90%` theo Split Conformal Prediction). |
| **Hành động nghiệp vụ (Action)** | 1) Cung cấp khung giá tham chiếu nhất quán cho người bán/môi giới khi niêm yết.<br>2) Hỗ trợ người mua đối chiếu giá chào so với khoảng dự đoán (cảnh báo nghiêng cao/thấp).<br>3) Hỗ trợ nhóm Analytics phát hiện drift/suy giảm chất lượng để quyết định review hoặc huấn luyện lại mô hình. |
| **Chỉ số đánh giá chính (Primary Metrics)** | Tỷ lệ dự đoán trong sai số tương đối **`±15%` (mục tiêu `≥ 80%`)**, cùng bộ chỉ số hồi quy theo `USD` và `%`: **`RMSE ≤ $30,000`**, **`MAE ≤ $20,000`**, **`MAPE ≤ 12%`**, **`R² ≥ 0.85`** và chi phí sai số bất đối xứng proxy (`Expected Error Cost`). |
| **Chỉ số rào chắn (Guardrails)** | • Tỷ lệ định giá lệch nghiêm trọng (`> +15%` hoặc `< -15%`) được theo dõi riêng ở hai chiều.<br>• Coverage biên của khoảng dự đoán đạt mục tiêu **`90%`** (kèm kiểm soát độ rộng khoảng theo USD).<br>• Theo dõi tỷ lệ input thiếu/không hợp lệ, unseen category và feature drift (`PSI`).<br>• Phản hồi API ổn định trên hạ tầng cloud free tier. |
| **Ràng buộc & Giới hạn thực tế (Constraints)** | Toàn bộ mã nguồn viết bằng Python (không dùng AutoML/no-code); triển khai trên nền tảng miễn phí (Render / Hugging Face Spaces / Streamlit Community Cloud); kết hợp dữ liệu Kaggle Ames Housing và dữ liệu ngữ cảnh tự sinh có Data Dictionary minh bạch. |

### 1.2 Giới hạn phạm vi & Lưu ý bối cảnh
- Bộ dữ liệu Kaggle không chứa ngày đăng tin (`listing date`) thực tế, do đó `YrSold/MoSold` được sử dụng như **proxy lịch sử** cho thời điểm tham chiếu định giá.
- Kết quả mô hình phản ánh mặt bằng giá lịch sử Ames (2006–2010), **không** đại diện cho giá thị trường hiện tại (2026) và **không** thay thế thẩm định pháp lý chuyên nghiệp.
- Không suy ra tác động kinh doanh thực tế (doanh thu, tỷ lệ chốt giao dịch, số ngày bán thật) chỉ từ các chỉ số đánh giá mô hình offline.

---

## 2. Cây KPI (KPI Tree), Baseline & Ngưỡng Đánh giá

Toàn bộ ngưỡng đánh giá dưới đây được chốt thống nhất theo `docs/kpi_cost.md` (dùng làm chuẩn đối chiếu cho Module 5 và Module 7):

```text
[OUTCOME KPI — ĐO ĐƯỢC TRÊN DỮ LIỆU]
Tỷ lệ dự đoán nằm trong ngưỡng sai số tương đối ±15% (In-band Accuracy)
  • Công thức: share(|ŷᵢ − yᵢ| / yᵢ ≤ 0.15)
  • Mục tiêu đề xuất: ≥ 80%
  • Liên kết nghiệp vụ (giả định minh họa): tăng độ tin cậy giá tham chiếu, hỗ trợ giảm rủi ro niêm yết lệch quá cao hoặc quá thấp
│
├── [DRIVER 1] Độ chính xác định giá & Sai lệch hai chiều (Model Accuracy & Bias)
│     ├── MAE  (USD): trung bình |ŷᵢ − yᵢ|                 → Mục tiêu: ≤ $20,000
│     ├── RMSE (USD): căn bậc hai trung bình (ŷᵢ − yᵢ)²    → Mục tiêu: ≤ $30,000
│     ├── MAPE (%):   trung bình |ŷᵢ − yᵢ| / yᵢ × 100      → Mục tiêu: ≤ 12%
│     ├── R²:         1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²         → Mục tiêu: ≥ 0.85
│     ├── Tỷ lệ Overvaluation:  share((ŷᵢ − yᵢ) / yᵢ > +0.15)
│     └── Tỷ lệ Undervaluation: share((ŷᵢ − yᵢ) / yᵢ < −0.15)
│
├── [DRIVER 2] Độ tin cậy của khoảng dự đoán (Uncertainty Quantification)
│     ├── Marginal Coverage: tỷ lệ yᵢ ∈ [lower_bound, upper_bound] → Mục tiêu biên: 90%
│     └── Mean Interval Width (USD): trung bình (upper_bound − lower_bound)
│
└── [LEADING INDICATORS] Sức khỏe vận hành & Giám sát sau triển khai (Monitoring)
      ├── Tỷ lệ dữ liệu đầu vào thiếu / không hợp lệ (missing / invalid rate)
      ├── Tỷ lệ giá trị phân loại chưa từng gặp (unseen categories)
      └── Feature Drift (PSI) & Rolling RMSE/MAE khi có nhãn thực tế đến muộn
```

### Bảng tổng hợp công thức và ngưỡng KPI chốt

Với từng quan sát có giá thực tế $y_i > 0$, giá dự đoán $\hat{y}_i$ (đã chuyển về đơn vị `USD`), và tổng số quan sát đánh giá là $n$:

| Chỉ số | Định nghĩa / Công thức | Đơn vị & Ngưỡng mục tiêu |
|---|---|---|
| **In-band (±15%)** | $\frac{1}{n}\sum \mathbb{I}\left(\frac{|\hat{y}_i - y_i|}{y_i} \le 0.15\right)$ | `%` — mục tiêu **`≥ 80%`** |
| **MAE** | $\frac{1}{n}\sum |\hat{y}_i - y_i|$ | `USD` — mục tiêu **`≤ $20,000`** |
| **RMSE** | $\sqrt{\frac{1}{n}\sum (\hat{y}_i - y_i)^2}$ | `USD` — mục tiêu **`≤ $30,000`** |
| **MAPE** | $\frac{100}{n}\sum \frac{|\hat{y}_i - y_i|}{y_i}$ | `%` — mục tiêu **`≤ 12%`** |
| **R²** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Không đơn vị — mục tiêu **`≥ 0.85`** |
| **Overvaluation (> +15%)** | $\frac{1}{n}\sum \mathbb{I}\left(\frac{\hat{y}_i - y_i}{y_i} > 0.15\right)$ | `%` (theo dõi sai lệch dương nghiêm trọng) |
| **Undervaluation (< -15%)** | $\frac{1}{n}\sum \mathbb{I}\left(\frac{\hat{y}_i - y_i}{y_i} < -0.15\right)$ | `%` (theo dõi sai lệch âm nghiêm trọng) |
| **Interval Coverage** | $\frac{1}{n}\sum \mathbb{I}(y_i \in [\text{Lower}_i, \text{Upper}_i])$ | `%` — mục tiêu biên **`90%`** (không diễn giải là xác suất 90% cho từng căn đơn lẻ) |
| **Mean Interval Width** | $\frac{1}{n}\sum (\text{Upper}_i - \text{Lower}_i)$ | `USD` (càng hẹp càng hữu ích khi đạt coverage mục tiêu) |

### Quy tắc Baseline & Đánh giá chống rò rỉ
- **Baseline:** Dự đoán bằng **trung vị `SalePrice` của phần huấn luyện** (trong 5-fold CV, tính trung vị chỉ từ train fold và chấm trên validation fold tương ứng).
- **Quy trình đánh giá:** So sánh baseline và các mô hình ứng viên trên cùng 5-fold CV; hiệu chỉnh khoảng dự đoán trên tập `calibration` riêng; đánh giá đúng **1 lần duy nhất** trên tập `test` đã khóa. Nếu không đạt ngưỡng mục tiêu, báo cáo trung thực kết quả và hạn chế thay vì tinh chỉnh trên tập `test`.

---

## 3. Phân tích Chi phí Sai số Bất đối xứng (Asymmetric Error Costs)

Trên nền tảng đăng tin bất động sản, định giá lệch lên và lệch xuống gây hệ quả nghiệp vụ khác nhau:
- **Định giá quá cao (Overvaluation — $\hat{y}_i > y_i$):** Tin đăng kém cạnh tranh, giảm lượt xem/đặt lịch, kéo dài thời gian nằm trên thị trường và buộc phải giảm giá về sau.
- **Định giá quá thấp (Undervaluation — $\hat{y}_i < y_i$):** Người bán có nguy cơ bán hớ, chịu thiệt hại trực tiếp về giá trị tài sản và mất niềm tin vào công cụ định giá của nền tảng.

### Hàm chi phí proxy & 3 kịch bản phân tích độ nhạy
Với mỗi quan sát, chi phí proxy (đơn vị quy đổi `USD`) được định nghĩa theo `docs/kpi_cost.md`:

$$C_i = w_{\text{over}} \cdot \max(\hat{y}_i - y_i,\, 0) + w_{\text{under}} \cdot \max(y_i - \hat{y}_i,\, 0)$$

Báo cáo giá trị trung bình $\frac{1}{n}\sum_{i=1}^{n} C_i$ đồng thời cho 3 kịch bản trọng số $(w_{\text{over}}, w_{\text{under}})$:

| Kịch bản | Trọng số $(w_{\text{over}}, w_{\text{under}})$ | Diễn giải nghiệp vụ |
|---|---|---|
| **Cân bằng** | `(1.0, 1.0)` | Sai lệch cao và sai lệch thấp chịu mức phạt tương đương (tương ứng MAE). |
| **Nhạy với Overvaluation** | `(1.5, 1.0)` | Phạt nặng hơn khi dự đoán cao hơn thực tế (ưu tiên tránh tồn kho kéo dài, giảm tỷ lệ phải hạ giá). |
| **Nhạy với Undervaluation** | `(1.0, 1.5)` | Phạt nặng hơn khi dự đoán thấp hơn thực tế (ưu tiên bảo vệ giá trị tài sản cho chủ nhà và giữ chân người đăng tin). |

> *Lưu ý:* Các trọng số trên là giả định phân tích độ nhạy (cost proxy), không đại diện cho thiệt hại tài chính thực tế đã quan sát. Khi báo cáo kết quả mô hình, luôn đi kèm cỡ mẫu $n$, phiên bản mô hình và tập đánh giá.

---

## 4. Nguồn Dữ liệu Gốc & Thiết kế Sinh Dữ liệu Ngữ cảnh bằng Python

### 4.1 Dữ liệu gốc Kaggle (`data/raw/` — bất biến)
- **Nguồn:** Kaggle Competition *House Prices — Advanced Regression Techniques* (Ames, Iowa).
- **Kiểm kê thực tế (`docs/raw_manifest.md`):**
  - `data/raw/train.csv`: **1,460 dòng × 81 cột** (SHA-256: `1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41`), `Id` duy nhất 100%, `SalePrice > 0` (`$34,900` – `$755,000`), gồm 25 khu vực (`Neighborhood`), giai đoạn `2006-01` đến `2010-07`.
  - `data/raw/test.csv`: **1,459 dòng × 80 cột** (không có `SalePrice`, không dùng cho chấm điểm nội bộ).

### 4.2 Kiến trúc sinh dữ liệu tổng hợp không rò rỉ (`src/generate_synthetic.py`, `v1.2.0`)
Để khắc phục hoàn toàn lỗi rò rỉ biến mục tiêu và các trường hợp biên đặc thù của bộ Ames Housing, pipeline sinh dữ liệu (`version = 1.2.0`, `seed = 42`) tuân thủ các nguyên tắc:
1. **Chống Target Leakage tuyệt đối:** Hàm sinh chỉ được phép đọc 9 cột trước giao dịch (`Id`, `Neighborhood`, `YearBuilt`, `YearRemodAdd`, `GrLivArea`, `OverallQual`, `OverallCond`, `YrSold`, `MoSold`) và ném lỗi `ValueError` nếu phát hiện `SalePrice` trong đầu vào.
2. **Tái lập ở cấp độ từng căn nhà (Row-Level Determinism):** Mỗi bản ghi khởi tạo RNG riêng từ hàm băm `SHA-256(f"{seed}:{Id}")`, đảm bảo cùng một `Id` luôn sinh ra giá trị giống hệt nhau dù chạy trên tập đầy đủ, tập con (sau khi lọc ngoại lai) hay tách batch `train.csv` / `test.csv`.
3. **Xử lý đặc thù dữ liệu Ames & Kiểm toán đủ 3 lỗi thời gian:**
   - Quy tắc pre-1950 (`YearBuilt < 1950 & YearRemodAdd == 1950`, gồm **166 bản ghi** trong `train.csv`): quy ước là chưa ghi nhận cải tạo (`RenovationCount = 0`, `RenovationLevel = "None"`).
   - Tự động log cả **3 điều kiện bất thường thời gian** (`YrSold < YearRemodAdd`, `YrSold < YearBuilt`, `YearRemodAdd < YearBuilt`) kèm số lượng và `Id` vào `generation_metadata.json` và `reports/merge_qc.md` để làm bằng chứng cho Module 3 (trên `train.csv` ghi nhận 1 trường hợp `Id = 524` với `YrSold < YearRemodAdd`, kẹp `recency = max(0, YrSold - YearRemodAdd)`).
4. **Nhiễu khoảng cách không lệch tâm:** Các biến `DistanceTo*` dùng nhiễu nhân `LogNormal(mean = -0.5·σ², σ)` có kỳ vọng đúng bằng `1.0`, giúp trung bình từng khu vực bám sát khoảng cách cơ sở thay vì bị đẩy lệch dương như nhiễu cộng Gamma.
5. **Train/Serve Parity cho Module 6–7:**
   - Tách hàm tái sử dụng `generate_context(df, market_df, seed, fallback_rate)` chạy được trên bất kỳ bảng đầu vào nào (`train.csv`, `test.csv`, batch monitoring).
   - `lookup_prior_month_rate()` tự động fallback về input người dùng hoặc lãi suất tháng mới nhất (`2010-07`: `5.45%`) kèm cờ cảnh báo khi tra cứu ngoài dải `2005-12..2010-07`.
   - Nếu `Neighborhood` bị thiếu hoặc nằm ngoài 25 khu vực đã biết lúc deploy, API từ chối bằng Pydantic validation (khuyến nghị cho dropdown Streamlit) hoặc fallback về global median kèm cảnh báo. Pipeline inference ở Module 6 **không** gọi bước sinh `DaysOnMarket`.
6. **Tách 2 bảng ngữ cảnh theo đúng grain:**
   - `data/synthetic/market_context.csv` (**56 dòng**, từ `2005-12` đến `2010-07`): lãi suất địa phương theo tháng (`LocalInterestRate`) theo bước ngẫu nhiên mượt có chặn biên `[2.0%, 10.0%]`, sinh thêm tháng `2005-12` để tra cứu độ trễ 1 tháng (`t - 1`).
   - `data/synthetic/property_context.csv` (**1,460 dòng**, quan hệ 1:1 theo `Id`): gồm 3 khoảng cách tiện ích, 2 biến lịch sử cải tạo và `DaysOnMarket`.
7. **Phân vùng khoảng cách địa lý giả định (không xếp hạng theo giá bán):** 25 khu vực Ames được chia theo 3 vành đai không gian giả định (*Central / University Core*, *Inner Suburban*, *Outer / Perimeter Suburban*). Lưu ý ở Module 2–5: do hiện tượng *suburban sprawl*, khoảng cách tới transit/bệnh viện tương quan dương với `SalePrice`; đồng thời do không dùng `SalePrice` để sinh dữ liệu, các biến tổng hợp dự kiến có tín hiệu ròng thấp và cộng tuyến một phần với `Neighborhood`/`HouseAge` (xử lý bằng VIF & Ablation ở Module 4–5).

---

## 5. Data Dictionary Hoàn chỉnh (Dữ liệu Tổng hợp)

Chi tiết đầy đủ được quản lý tại `docs/data_dictionary.md`. Mọi trường tổng hợp đều có đủ tên cột, kiểu dữ liệu, đơn vị, miền giá trị hợp lệ, logic sinh/giả định nghiệp vụ và quy tắc sử dụng:

### 5.1 Bảng `data/synthetic/property_context.csv` (1:1 theo `Id`)

| Tên cột | Kiểu dữ liệu | Đơn vị | Miền hợp lệ | Logic sinh dữ liệu & Giả định nghiệp vụ | Nguồn gốc | Vai trò trong mô hình |
|---|---|---|---|---|---|---|
| `Id` | `int64` | — | Số nguyên dương (duy nhất theo batch) | Khóa ngoại từ bảng đầu vào (sắp xếp tăng dần, không đóng cứng `1..1460`). | Raw / batch key | Khóa nối (không làm predictor) |
| `DistanceToSchool` | `float64` | `km` | `[0.1, 10.0]` | Khoảng cách cơ sở theo vùng địa lý × nhiễu nhân `LogNormal(mean=-0.5·σ², σ=0.25)` (`E[mult]=1.0`), chặn biên `[0.1, 10.0]`, làm tròn 2 chữ số. | Synthetic (`v1.2.0`) | Eligible predictor |
| `DistanceToHospital` | `float64` | `km` | `[0.2, 15.0]` | Khoảng cách cơ sở theo vùng địa lý × nhiễu nhân `LogNormal(mean=-0.5·σ², σ=0.25)` (`E[mult]=1.0`), chặn biên `[0.2, 15.0]`, làm tròn 2 chữ số. | Synthetic (`v1.2.0`) | Eligible predictor |
| `DistanceToTransit` | `float64` | `km` | `[0.1, 5.0]` | Khoảng cách cơ sở theo vùng địa lý × nhiễu nhân `LogNormal(mean=-0.5·σ², σ=0.28)` (`E[mult]=1.0`), chặn biên `[0.1, 5.0]`, làm tròn 2 chữ số. | Synthetic (`v1.2.0`) | Eligible predictor |
| `RenovationCount` | `int64` | `count` | `[0, 10]` | Nếu `YearRemodAdd <= YearBuilt` **hoặc** (`YearBuilt < 1950` và `YearRemodAdd == 1950`) → `0`; ngược lại `clip(1 + Poisson(0.35 + age/35), 1, 10)` với `age = max(0, YrSold - YearBuilt)`. | Synthetic (`v1.2.0`) | Eligible predictor |
| `RenovationLevel` | `string` (enum) | — | `{"None", "Minor", "Major"}` | `"None"` khi và chỉ khi `RenovationCount == 0`. Ngược lại lấy mẫu theo `recency = max(0, YrSold - YearRemodAdd)`: `P(Major) = 0.55` (≤ 5 năm), `0.40` (6–15 năm), `0.25` (> 15 năm). | Synthetic (`v1.2.0`) | Eligible predictor |
| `DaysOnMarket` | `int64` | `days` | `[1, 365]` | `Gamma(shape=2.5, scale=μ/2.5)` chặn biên `[1, 365]`, với `HouseAge = max(0, YrSold - YearBuilt)` và `μ = clip(48.0 - 4.2·(OverallQual - 5.5) - 1.8·(OverallCond - 5.5) + 0.18·min(HouseAge, 100) + 0.004·max(0, GrLivArea - 1500) + 5.5·(prior_rate - 5.5), 14.0, 140.0)`. **Không dùng `SalePrice`.** | Synthetic (`v1.2.0`) | **Chỉ dùng cho EDA — LOẠI KHỎI PREDICTOR** (API Module 6 không gọi sinh cột này) |

### 5.2 Bảng `data/synthetic/market_context.csv` (duy nhất theo tháng)

| Tên cột | Kiểu dữ liệu | Đơn vị | Miền hợp lệ | Logic sinh dữ liệu & Giả định nghiệp vụ | Nguồn gốc | Vai trò trong mô hình |
|---|---|---|---|---|---|---|
| `ReferenceYear` | `int64` | `year` | `2005..2010` | Năm dương lịch của quan sát vĩ mô. | Synthetic calendar | Khóa tra cứu tháng trước |
| `ReferenceMonth` | `int64` | `month` | `1..12` | Tháng dương lịch của quan sát vĩ mô. | Synthetic calendar | Khóa tra cứu tháng trước |
| `LocalInterestRate` | `float64` | `%/year` | `[2.0, 10.0]` | Bước ngẫu nhiên mượt có chặn biên khởi đầu `6.10%` tại `2005-12`, bước tháng `Normal(-0.02, 0.14)`, chặn biên `[2.0, 10.0]`. Tra cứu theo **tháng liền trước (`t - 1`)**; khi inference ngoài dải `2005-12..2010-07`, dùng input người dùng hoặc mặc định tháng mới nhất (`2010-07`: `5.45%`) kèm cảnh báo. | Synthetic (`v1.2.0`) | Eligible predictor (lagged lookup / scenario input) |

> *Lưu ý kỹ thuật:* Các biến tổng hợp phản ánh giả định kịch bản phục vụ huấn luyện quy trình phân tích end-to-end, không được diễn giải là hiệu ứng nhân quả thực nghiệm trên thị trường Ames.

---

## 6. Kiểm tra Chất lượng Merge (QC), Split Manifest & Kiểm thử Tự động

### 6.1 Kết quả Merge QC (`reports/merge_qc.md`, generator `v1.2.0`)
- `data/processed/merged_data.csv`: **1,460 dòng × 88 cột** (81 cột gốc + 7 cột synthetic; SHA-256: `840630442c8d154652c2bd1ea98c84c4bcdff26579415b1793ec81046b743462`).
- Kiểm tra toàn vẹn: **0 dòng trùng lặp**, **0 dòng bị mất**, **0 giá trị null** ở cả 7 cột synthetic, cột `SalePrice` khớp 100% bản gốc, ràng buộc `RenovationCount == 0 ⇔ RenovationLevel == "None"` đạt 100%.
- Kiểm tra đặc thù Ames & 3 lỗi thời gian: **166 bản ghi** (`YearBuilt < 1950 & YearRemodAdd == 1950`) được xử lý đúng về `RenovationCount = 0 / "None"`; `YrSold < YearRemodAdd`: **1 bản ghi** (`Id = 524`), `YrSold < YearBuilt`: **0**, `YearRemodAdd < YearBuilt`: **0** (tất cả đều được lưu vết trong `generation_metadata.json`).

| Trường tổng hợp | Min | Mean | Median (50%) | Std | Max | Độ nhạy Seed (`\|mean₄₂ − mean₄₃\|`) |
|---|---:|---:|---:|---:|---:|---:|
| `DistanceToSchool` (km) | 0.39 | 1.14 | 1.06 | 0.39 | 3.24 | 0.002 |
| `DistanceToHospital` (km) | 0.68 | 3.28 | 2.95 | 1.61 | 11.89 | 0.071 |
| `DistanceToTransit` (km) | 0.20 | 0.91 | 0.75 | 0.53 | 4.54 | 0.003 |
| `RenovationCount` | 0 | 0.94 | 0 | 1.58 | 10 | 0.013 |
| `DaysOnMarket` (days, EDA only) | 2 | 51.91 | 44.50 | 35.32 | 271 | 1.323 |
| `LocalInterestRate` (%/yr) | 5.41 | 5.66 | 5.63 | 0.16 | 6.15 | — (cùng chuỗi macro) |

Phân bố `RenovationLevel`: `None = 930` (63.7%), `Minor = 313` (21.4%), `Major = 217` (14.9%).
Biểu đồ kiểm tra trực quan chuỗi 56 tháng lãi suất: `reports/figures/market_interest_rate_trend.png` (giá trị `2010-07` xác minh khớp `5.45%`).

### 6.2 Khóa Split Manifest (`src/create_split.py` → `data/processed/split_manifest.csv`)
Phân chia được khóa **trước** khi thực hiện EDA theo target, làm sạch học tham số (imputation/encoding) và huấn luyện mô hình (`split_version = 1.0.0`, `seed = 42`, SHA-256: `fa5b2086c9dbe693901f4642eaf1303510fb78fc1154debd6c9fd0eba44eb76c`):

| Partition | Quy tắc phân chia | Giai đoạn | Số bản ghi | Tỷ lệ |
|---|---|---|---:|---:|
| **`train`** | 70% tập development (`seed = 42`) | `2006-01` → `2009-10` | **874** | **59.86%** |
| **`calibration`** | 15% tập development (`seed = 42`, hiệu chỉnh khoảng tin cậy) | `2006-01` → `2009-10` | **187** | **12.81%** |
| **`test`** | 15% tập development (`seed = 42`, khóa đánh giá cuối cùng 1 lần) | `2006-01` → `2009-10` | **187** | **12.81%** |
| **`replay`** | Cắt tròn tháng mới nhất gần 15% (`>= 2009-11`, mô phỏng monitoring) | `2009-11` → `2010-07` | **212** | **14.52%** |
| **Tổng cộng** | **Rời nhau đôi một (disjoint) & phủ đủ 100% (exhaustive)** | `2006-01` → `2010-07` | **1,460** | **100.00%** |

### 6.3 Kiểm thử tự động (`tests/test_data_and_split.py`)
Lệnh kiểm thử `python -m unittest discover -s tests -v` đã chạy và đạt **12/12 tests PASS** (bổ sung kiểm thử `test_row_level_subset_invariance` và `test_all_three_chronology_anomalies_logged` trên `test.csv`).

---

## 7. Định hướng Thử nghiệm Thí điểm (Cho Module 8) & Bằng chứng Bàn giao Module 1

### 7.1 Đề xuất Pilot Design (giả lập cho khuyến nghị triển khai Module 8)
- **Phạm vi:** Thử nghiệm A/B trong 8 tuần tại 2–3 khu vực (`Neighborhood`) có thanh khoản cao nhất nếu nền tảng áp dụng công cụ ngoài thực tế.
- **Thiết kế:** Chia ngẫu nhiên 50/50 tin đăng mới giữa Nhóm Control (người bán tự định giá) và Nhóm Treatment (hiển thị giá ước tính + khoảng tin cậy 90% từ API).
- **Đánh giá & Rào chắn:** So sánh tỷ lệ giao dịch thành công và mức chênh lệch giữa giá chào với giá chốt, đồng thời giữ rào chắn không gây tăng tỷ lệ khiếu nại người bán hay bán dưới giá trị thực. *(Đây là đề xuất phương pháp đánh giá thực địa cho Module 8, không phải kết quả đã quan sát từ dữ liệu lịch sử Ames).*

### 7.2 Danh mục sản phẩm bàn giao Module 1

| Hạng mục | Đường dẫn file | Trạng thái |
|---|---|---|
| Raw Data Manifest | `docs/raw_manifest.md` & `data/raw/` | Hoàn thành |
| KPI Tree & Cost Definition | `docs/kpi_cost.md` | Hoàn thành |
| Synthetic Data Generator | `src/generate_synthetic.py` | Hoàn thành (`v1.2.0`, `seed=42`) |
| Synthetic Tables, Chart & Metadata | `data/synthetic/property_context.csv`, `market_context.csv`, `generation_metadata.json`, `reports/figures/market_interest_rate_trend.png` | Hoàn thành |
| Complete Data Dictionary | `docs/data_dictionary.md` | Hoàn thành (`v1.2.0`) |
| Merged Dataset & QC Report | `data/processed/merged_data.csv`, `reports/merge_qc.md` | Hoàn thành |
| Split Manifest & Metadata | `src/create_split.py`, `data/processed/split_manifest.csv`, `split_metadata.json` | Hoàn thành (`v1.0.0`, `seed=42`) |
| Automated Contract Tests | `tests/test_data_and_split.py` | Hoàn thành (**12/12 PASS**) |
| Báo cáo tổng hợp Module 1 | `reports/report_v1.md` | Hoàn thành (`v1.3`) |
