# Module 2 — Báo cáo Exploratory Data Analysis (EDA v2.2)

- **Dự án:** House Price Prediction for a Real Estate Listing Platform (*HomeValue Analytics*)
- **Notebook thực thi:** `notebooks/02_eda.ipynb` (đã chạy trọn vẹn 7 bước chuẩn Section 3.2, 0 lỗi)
- **Dữ liệu đầu vào:** `data/processed/merged_data.csv` (`v1.2.0`, 1,460 × 88) & `data/processed/split_manifest.csv` (`v1.0.0`)
- **Phạm vi chống rò rỉ (Anti-Leakage):** Toàn bộ thống kê và biểu đồ liên quan tới `SalePrice` **chỉ tính trên phân vùng `partition == "train"` (`n = 874`, giai đoạn `2006-01` → `2009-10`)**; tuyệt đối không nhìn nhãn của `calibration` (`187`), `test` (`187`) và `replay` (`212`). Không sửa hay xóa dữ liệu trong bước EDA.
- **Ngưỡng KPI tham chiếu (chốt theo `docs/kpi_cost.md` & `reports/report_v1.md`):** Tỷ lệ dự đoán trong **`±15%` ≥ 80%**, **`MAE ≤ $20,000`**, **`RMSE ≤ $30,000`**, **`MAPE ≤ 12%`**, **`R² ≥ 0.85`**, coverage biên **`90%`**.

---

## 1. Mục tiêu Khám phá & Giả thuyết Kiểm chứng (Bước 1)

**Câu hỏi nghiệp vụ:** *"Với các đặc điểm cấu trúc, vị trí và bối cảnh thị trường của một bất động sản, giá thị trường ước tính là bao nhiêu và độ tin cậy của ước tính đó như thế nào?"*

6 câu hỏi khám phá mở được kiểm chứng trên `df_train` (`n = 874`):
1. `SalePrice` có lệch phải mạnh đến mức cần `log1p(SalePrice)` cho mô hình tuyến tính không?
2. Những đặc trưng cấu trúc nào chi phối `SalePrice` mạnh nhất?
3. Phân khúc `Neighborhood` / `BldgType` / `OverallQual` nào có phương sai giá cao nhất (rủi ro vượt ngưỡng `±15%`)?
4. Các căn `GrLivArea > 4,000 sq ft` là nhà siêu sang thật hay giao dịch bất thường?
5. Các biến tổng hợp `v1.2.0` (`DistanceTo*`, `Renovation*`, `LocalInterestRate`, `DaysOnMarket`) có hợp lý và thể hiện hiện tượng *suburban sprawl* không?
6. Những cặp biến dự báo nào có đa cộng tuyến cao (`|r| > 0.70`) cần kiểm tra VIF ở Module 4?

---

## 2. Kiểm kê Dữ liệu sau Join & Phân loại Biến (Bước 2–3)

| Bảng dữ liệu | Số dòng | Số cột | Khóa duy nhất | Grain |
|---|---:|---:|---:|---|
| `data/raw/train.csv` | 1,460 | 81 | 1,460 (`Id`) | 1 dòng = 1 giao dịch lịch sử |
| `data/synthetic/property_context.csv` | 1,460 | 7 | 1,460 (`Id`) | 1 dòng = 1 ngữ cảnh bất động sản (`v1.2.0`) |
| `data/synthetic/market_context.csv` | 56 | 3 | 56 (`Year, Month`) | 1 dòng = 1 tháng (`2005-12..2010-07`) |
| `data/processed/merged_data.csv` | 1,460 | 88 | 1,460 (`Id`) | Join 1:1 `Id` + N:1 lagged `t-1` (0 fanout) |
| `data/processed/split_manifest.csv` | 1,460 | 5 | 1,460 (`Id`) | `train=874 (59.86%)`, `calibration=187`, `test=187`, `replay=212` |

**Phân loại 88 cột theo bản chất nghiệp vụ:**
- **Key / Target / EDA-only (3):** `Id`, `SalePrice`, `DaysOnMarket`.
- **Biến tính tạm chỉ dùng trong bộ nhớ cho EDA (3 — không ghi vào `data/`):**
  - `HouseAge = max(0, YrSold - YearBuilt)` *(đơn vị: năm)*
  - `PricePerSqm = SalePrice / (GrLivArea × 0.09290304)` *(đơn vị: USD/m² — **tuyệt đối không đưa vào predictor**)*
  - `AmenityScore = 100 × [0.4 / (1 + DistanceToSchool) + 0.3 / (1 + DistanceToHospital) + 0.3 / (1 + DistanceToTransit)]` *(thang điểm tổng hợp `0–100` theo `docs/DATA_MODEL_CONTRACT.md` §4)*
- **Temporal (5):** `YearBuilt`, `YearRemodAdd`, `GarageYrBlt`, `YrSold`, `MoSold`.
- **Ordinal (23):** `OverallQual`, `OverallCond`, `ExterQual`, `BsmtQual`, `KitchenQual`, `RenovationLevel`, ...
- **Nominal (24):** `MSSubClass` *(lưu dạng số nguyên nhưng bản chất là mã danh nghĩa)*, `Neighborhood`, `BldgType`, `HouseStyle`, `SaleCondition`, ...
- **Numeric Discrete (10):** `FullBath`, `HalfBath`, `BedroomAbvGr`, `GarageCars`, `RenovationCount`, ...
- **Numeric Continuous (23):** `GrLivArea`, `LotArea`, `TotalBsmtSF`, `1stFlrSF`, `DistanceTo*`, `LocalInterestRate`, ...

---

## 3. Data Quality Scorecard trên `df_train` (`n = 874`, Bước 4)

### 3.1 Kiểm tra Toàn vẹn, Thời gian & Nhất quán
| Chiều chất lượng | Quy tắc kiểm tra | Kết quả trên `df_train` (`n = 874`) | Trạng thái |
|---|---|---|---|
| **Uniqueness** | Trùng `Id` / trùng toàn dòng | `0` trùng khóa, `0` trùng dòng | PASS |
| **Validity** | Diện tích âm (`LotArea`, `GrLivArea`, `TotalBsmtSF`, `GarageArea`) | `0` ô vi phạm | PASS |
| **Chronology** | `YrSold < YearBuilt` / `YearRemodAdd < YearBuilt` | `0` dòng vi phạm | PASS |
| **Chronology** | `YrSold < YearRemodAdd` | **`1` dòng (`Id = 524`: `2007 < 2008`)** | **FLAG (`DQ-04`)** |
| **Domain** | Ames pre-1950 sentinel (`YearBuilt < 1950 & YearRemodAdd == 1950`) | **`103` dòng** trong train (`166` toàn bộ) | Đã xử lý ở synthetic `v1.2.0` |
| **Consistency** | `TotalBsmtSF == Fin1 + Fin2 + Unf` & `GrLivArea == 1st + 2nd + LowQual` | `100%` khớp | PASS |

### 3.2 Completeness (Structural Absence vs True Accidental NA)
Kiểm tra bản gốc `data/raw/train.csv` với `keep_default_na=False` trên `df_train` (`n = 874`) cho thấy sự phân tách quan trọng mà đọc mặc định bằng Pandas dễ che khuất:
- **Vắng mặt cấu trúc (Structural Absence — 16 nhóm cột):** 15 cột dùng `NA` (`PoolQC` 99.43%, `MiscFeature` 97.14%, `Alley` 92.68%, `Fence` 81.12%, `FireplaceQu` 47.14%, 5 cột `Garage*` 5.95%, 5 cột `Bsmt*` 2.17%–2.29%) **và** **`MasVnrType`** có **`526` dòng (`60.18%`) mang chuỗi hợp lệ `"None"`** (không có ốp đá/gạch mặt ngoài, tương ứng `MasVnrArea == 0`).
- **Thiếu dữ liệu thực sự (True Accidental NA):**
  - `LotFrontage`: **`149` dòng (`17.05%`)**.
  - `MasVnrType` (true `NA`) & `MasVnrArea`: đúng **`2` dòng (`0.23%`)** khớp nhau hoàn toàn.
  - **2 căn có tầng hầm nhưng thiếu ngẫu nhiên 1 thuộc tính (`TotalBsmtSF > 0`, `BsmtQual = Gd`):** `Id = 949` (`TotalBsmtSF = 936`) thiếu `BsmtExposure`, và `Id = 333` (`TotalBsmtSF = 3,206`) thiếu `BsmtFinType2` (giải thích chênh lệch `20` vs `19` NA trong nhóm `Bsmt*`).
  - `Electrical`: `0` NA trên `df_train`, nhưng pipeline Module 3 vẫn cấu hình mode imputer (fit hoàn toàn trên `train`) như biện pháp phòng vệ schema cho dữ liệu mới/phân vùng khác (kiểm tra tính đầy đủ ở mức input `X` không vi phạm anti-leakage).

![Data Completeness Profile on Train](figures/eda_01_missingness_profile.png)

### 3.3 Thống kê Ngoại lai (Chỉ gắn cờ — Không xóa) & Biến Gần Hằng số
- **Outlier Profiling (`df_train`):** `SalePrice` (`37` IQR / `13` `|z|>3`), `GrLivArea` (`19` / `10`), `LotArea` (`35` / `7`), `TotalBsmtSF` (`38` / `7`), `1stFlrSF` (`13` / `9`), `GarageArea` (`14` / `5`), `DaysOnMarket` (`35` / `12`).
- **Biến phân loại mất cân bằng `≥ 95%` (`DQ-07`):** `Utilities` (`100.00%` `AllPub` — hằng số trên train), `Street` (`99.89%` `Pave`), `PoolQC` (`99.43%` `NA`), `Condition2` (`98.74%` `Norm`), `RoofMatl` (`98.05%` `CompShg`), `Heating` (`97.25%` `GasA`), `MiscFeature` (`97.14%` `NA`).

---

## 4. Phân tích Đơn biến & Đa biến trên `df_train` (`n = 874`, Bước 5–6)

### 4.1 Phân phối Biến Mục tiêu `SalePrice` (Gốc vs `log1p`)
| Chỉ số | `SalePrice` gốc (USD) | `ln(1 + SalePrice)` |
|---|---:|---:|
| Count | 874 | 874 |
| Mean | **$181,343** | 12.026 |
| Median | **$163,700** | 12.006 |
| Std / IQR | $81,033 / $84,000 | 0.397 / 0.498 |
| Min – Max | $37,900 – $755,000 | 10.543 – 13.534 |
| **Skewness** | **+2.114** (lệch phải mạnh) | **+0.208** (gần chuẩn) |
| **Kurtosis** | **+8.239** (đuôi nặng) | **+0.915** |

![SalePrice Raw vs Log1p Distribution](figures/eda_02_saleprice_distribution.png)

### 4.2 Phân phối Biến Cấu trúc & Biến Tổng hợp Chính
`LotArea` lệch phải cực mạnh (`skew = 12.40`), `TotalBsmtSF` (`2.18`) và `GrLivArea` (`1.68`) lệch phải vừa. Các biến tổng hợp `DistanceToSchool` (mean `1.13 km`), `DistanceToHospital` (`3.23 km`), `DistanceToTransit` (`0.91 km`) và `DaysOnMarket` (median `44 ngày`) phân phối tự nhiên, không bị lệch tâm.

![Univariate Distributions](figures/eda_03_univariate_structural_synthetic.png)

### 4.3 Tương quan Top 15 (Pearson & Spearman) & Ngoại lai `GrLivArea`
- **Top động lực giá mạnh nhất:** `OverallQual` (`r = +0.784`, `ρ = +0.809`), `GrLivArea` (`r = +0.707`, `ρ = +0.734`), `GarageCars` (`r = +0.633`, `ρ = +0.696`), `GarageArea` (`r = +0.625`), `1stFlrSF` (`r = +0.601`), `TotalBsmtSF` (`r = +0.591`), `FullBath` (`r = +0.570`), `YearBuilt` (`r = +0.497`, `ρ = +0.643`), `HouseAge` (`r = -0.497`, `ρ = -0.640`).
- **Tín hiệu phi tuyến rõ rệt ở `YearBuilt` / `HouseAge`:** Chênh lệch giữa Spearman và Pearson lên tới **`Δ = 0.146`** (`+0.643` vs `+0.497`), là bằng chứng định lượng cho quan hệ đơn điệu phi tuyến (giá tăng dốc mạnh ở nhóm nhà mới xây) — củng cố lý do cần dùng mô hình cây (`RF`, `XGBoost`/`LightGBM`) hoặc biến đổi phi tuyến ở Module 4–5.
- **Tách bạch ngoại lai diện tích `> 4,000 sq ft` & hiệu ứng "cái phễu" (Heteroscedasticity):**
  - **2 giao dịch `Partial` bất thường (`DQ-03`):** `Id = 524` (`4,676 sq ft`, `$184,750`, `Edwards` — **đồng thời vi phạm thời gian `DQ-04`: `YrSold = 2007 < YearRemodAdd = 2008`**) và `Id = 1299` (`5,642 sq ft`, `$160,000`, `Edwards`) kéo lệch mạnh đường hồi quy tuyến tính.
  - **2 nhà siêu sang hợp lệ (giữ lại):** `Id = 692` (`4,316 sq ft`, `$755,000`, `Normal`, `NoRidge`) và `Id = 1183` (`4,476 sq ft`, `$745,000`, `Abnorml`, `NoRidge`). Dù `Id = 1183` mang nhãn `Abnorml`, mức giá `$745,000` hoàn toàn khớp với quỹ đạo diện tích `4,476 sq ft` và `OverallQual = 10` (khác hẳn `Id = 524, 1299` lệch sâu xuống dưới), nên quyết định giữ lại là có cơ sở.
  - **Hiệu ứng cái phễu:** Đám mây điểm mở rộng dần khi `GrLivArea` tăng (từ biên độ `~$50k` ở `1,000 sq ft` lên `~$400k` ở `3,000 sq ft`), chứng tỏ phương sai thay đổi (*heteroscedasticity*) — càng củng cố việc dùng `log1p(SalePrice)` và khoảng dự đoán thích ứng.

![Top 15 Correlations with SalePrice](figures/eda_04_top_correlations.png)

![GrLivArea vs SalePrice Outliers](figures/eda_05_grlivarea_outliers.png)

### 4.4 So sánh Phân khúc theo Vị trí, Loại hình, Chất lượng & Tuổi nhà
- **Theo vị trí (`Neighborhood`):** Nhóm dẫn đầu (`NridgHt` median `$309k`, `n=45`; `NoRidge` `$306k`, `n=22`; `StoneBr` `$286k`, `n=17`, đơn giá `$1,804/m²`) cao gấp **~3.3 lần** nhóm thấp nhất (`MeadowV` `$92k`, `n=9`; `IDOTRR` `$104.8k`, `n=22`; `BrDale` `$112k`, `n=11`). Các khu có hệ số biến thiên (`CV = std/mean`) cao nhất (`OldTown` `46%`, `NoRidge` `42%`, `Crawfor` `36%`, `StoneBr` `33%`) và các khu ít mẫu (`Blueste n=2`, `NPkVill n=5`, `Veenker n=8`, `MeadowV n=9`) là phân khúc dễ vượt ngưỡng KPI `±15%` nhất.
- **Theo loại hình (`BldgType`):** Nhà phố đầu hồi `TwnhsE` (`n = 75`) đạt đơn giá trung vị cao nhất (**`$1,467/m²`**, median `$171.9k`), cao hơn cả nhà đơn lập `1Fam` (`n = 730`, **`$1,302/m²`**, `$167.7k`) và `Twnhs` (`n = 25`, `$1,249/m²`); thấp nhất là `Duplex` (`n = 25`, `$906/m²`) và `2fmCon` (`n = 19`, `$893/m²`).
- **Theo chất lượng (`OverallQual`):** Giá tăng phi tuyến mạnh ở nửa trên — median nhảy từ bậc `7` (`$196k`, `n=191`) → bậc `8` (`$266k`, `n=107`) → bậc `9` (`$343.8k`, `n=24`) → bậc `10` (`$439.0k`, `n=14`, `std = $178.5k`). Đáng lưu ý, bậc `1` và bậc `2` chỉ có **`n = 1`** mẫu mỗi nhóm trong `df_train` (rủi ro cao khi dự báo ở đuôi thấp).
- **Theo tuổi nhà (`HouseAge`) & Cải tạo (`RenovationLevel`):** Nhóm nhà mới `0–10 tuổi` (`n = 273`, median **`$215k`**) cao hơn hẳn nhóm `11–30 tuổi` (`$188k`, `n=124`), `31–50 tuổi` (`$143.2k`, `n=211`) và `> 50 tuổi` (`$125k`, `n=266`); trong nhóm nhà cũ (`> 40 tuổi`), các căn có lịch sử cải tạo (`Minor`/`Major`) có xu hướng nằm ở vùng giá cao hơn nhóm `None`.

![Segmented Price Patterns](figures/eda_06_segmented_prices.png)

### 4.5 Xu hướng Thời gian (`YrSold`), Biến Ngữ cảnh Tổng hợp & Đa cộng tuyến
- **Xu hướng theo năm (`YrSold`), mùa vụ (`MoSold`) & `LocalInterestRate` trên `df_train`:** Mặt bằng giá Ames nhìn chung **đi ngang ổn định** trong giai đoạn `2006–2009*` (`2006`: `$164.5k`, `n=223`; `2007`: `$163.9k`, `n=223`; `2008`: `$161.0k`, `n=216`; `2009* [Jan–Oct]`: `$164.7k`, `n=212` — biến động chỉ `~2%`). Về mùa vụ (`MoSold`), khối lượng giao dịch tập trung rất mạnh vào cao điểm **tháng 5–7** (`422/874` căn = **`48.3%`**; đỉnh tháng 7: `159` căn) so với mùa đông tháng 1–2 (`29–30` căn/tháng), nhưng median giá bán không tăng rõ theo mùa (`$147.5k–$171k` vào tháng 5–7; `$184.5k–$197.9k` vào tháng 11–12 với `n=32–33`), nên `MoSold` phản ánh chu kỳ thanh khoản hơn là động lực giá chính. Biến lãi suất tổng hợp `LocalInterestRate` gần như độc lập với biến cấu trúc, có tương quan rất nhỏ với `SalePrice` (`r = -0.053`) và tương quan dương yếu đúng chiều giả định với `DaysOnMarket` (`r = +0.047`, `ρ = +0.009` — yếu do biên độ lãi suất giai đoạn 2006–2009 hẹp, `std = 0.16%`).
- **Hiện tượng *Suburban Sprawl* & Cơ chế cộng tuyến của biến tổng hợp (không diễn giải nhân quả):** Trên `df_train`, `DistanceToSchool` (`r = +0.321`), `DistanceToHospital` (`r = +0.367`), `DistanceToTransit` (`r = +0.414`) tương quan dương với `SalePrice` (`AmenityScore` `r = -0.444`). Heatmap `eda_08` giải thích rõ cơ chế đằng sau: `DistanceToHospital` và `DistanceToTransit` tương quan mạnh với `YearBuilt` (`+0.62`, `+0.57`) và đối dấu với `HouseAge` (`-0.62`, `-0.57`), đồng thời tương quan nội bộ với nhau (`0.52–0.67`) — nhà càng mới càng tập trung ở vành đai ngoại ô. `DaysOnMarket` (EDA-only, `r = -0.200`) giảm theo `OverallQual` đúng logic kịch bản.
- **Các cặp đa cộng tuyến mạnh (`|r| ≥ 0.70`, `DQ-06`):** `YearBuilt`–`HouseAge` (`-0.999`), `GarageCars`–`GarageArea` (`+0.877`), `TotalBsmtSF`–`1stFlrSF` (`+0.848`), `GrLivArea`–`TotRmsAbvGrd` (`+0.830`), `YearBuilt`–`GarageYrBlt` (`+0.825`).

![Synthetic Contextual Sanity Checks](figures/eda_07_synthetic_sanity_checks.png)

![Multicollinearity Heatmap](figures/eda_08_multicollinearity_heatmap.png)

---

## 5. Key EDA Findings, Business Implications & Quality Findings Log (Bước 7)

### 5.1 5 Phát hiện Cốt lõi & Hàm ý Nghiệp vụ
1. **Lệch phải mạnh ở `SalePrice` (`skew = +2.114`):** Cần dùng `log1p(SalePrice)` khi huấn luyện mô hình tuyến tính/regularized và chuyển ngược `expm1` về USD để tối ưu trực tiếp KPI `±15%` và `MAPE ≤ 12%`.
2. **Bộ ba Chất lượng (`OverallQual`, `r=0.784`) – Diện tích (`GrLivArea`, `r=0.707`) – Vị trí (`Neighborhood`, chênh >3×)** quyết định phần lớn mặt bằng giá; là nhóm yếu tố chính cần hiển thị giải thích cho người dùng cuối.
3. **Biến động giá không đồng đều giữa các phân khúc:** `OldTown` (`CV=46%`), `NoRidge` (`CV=42%`) và các khu `n < 15` có nguy cơ vượt sai số `±15%` cao — cần đánh giá lỗi theo phân khúc và cung cấp khoảng dự đoán 90% rõ ràng ở Module 5–6.
4. **Cần phân tách ngoại lai bất thường khỏi nhà siêu sang thật:** `Id = 524, 1299` (`Partial`, `>4,600 sq ft`, `<$185k`) khác hẳn về bản chất giao dịch so với `Id = 692, 1183` (`>$745k`).
5. **Biến tổng hợp `v1.2.0` hợp lý nhưng cộng tuyến với vị trí:** Cần đánh giá đóng góp thực tế (không leakage) qua thí nghiệm **Ablation A/B/C** và kiểm tra **VIF** ở Module 4–5.

### 5.2 Quality Findings Log — Bàn giao Audit Trail sang Module 3 & Module 4

| Mã lỗi | Cột / Nhóm cột | Phát hiện trên `df_train` (`n = 874`) | Mức độ rủi ro tới KPI / Model | Hành động bàn giao cho Module 3 / Module 4 |
|---|---|---|---|---|
| **DQ-01** | `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`, `Bsmt*`, `MasVnrType` (`"None"`) | 15 cột có `NA` là **vắng mặt cấu trúc** + `MasVnrType` có **`526` dòng (`60.18%`)** là chuỗi `"None"` cấu trúc | **Cao** (xóa dòng sẽ mất gần hết dữ liệu; điền `0` cho `GarageYrBlt` sẽ tạo ngoại lai 2,000 năm) | Điền `"None"` (phân loại) hoặc `0` (diện tích/số lượng) + cờ `HasGarage`/`HasBasement`. **Ngoại lệ `GarageYrBlt`:** tuyệt đối không điền `0` — điền bằng `YearBuilt` (hoặc median train) kèm `HasGarage`, hoặc loại bỏ ở Module 4 do cộng tuyến cao với `YearBuilt` (`r = +0.825`) |
| **DQ-02** | `LotFrontage` (`149`), `MasVnrType`/`MasVnrArea` (`2` true NA), `BsmtExposure` (`Id=949`), `BsmtFinType2` (`Id=333`), `Electrical` | Thiếu dữ liệu thực sự (gồm cả 2 căn có tầng hầm nhưng thiếu lẻ 1 thuộc tính) | **Trung bình** | Fit imputer **chỉ trên train fold**: median theo `Neighborhood` cho `LotFrontage`, `0`/`"None"` cho `MasVnr*`, mode cho `Electrical` & 2 căn tầng hầm thiếu lẻ |
| **DQ-03** | `GrLivArea` vs `SalePrice` | 2 căn giao dịch `Partial` diện tích `>4,000 sq ft`, giá `<$200k` (`Id = 524` — **liên kết kép với `DQ-04`** — và `Id = 1299`); giữ nguyên 2 căn siêu sang (`Id = 692`, `Id = 1183`) | **Cao** (kéo lệch OLS, tăng RMSE/MAPE) | Cân nhắc loại `Id = 524, 1299` **chỉ trên tập `train`** ở Module 3 (giữ nguyên `calibration`/`test`/`replay` để đánh giá không thiên lệch, ghi log trước/sau) |
| **DQ-04** | `YrSold`, `YearRemodAdd`, `YearBuilt` | `Id = 524` có `YrSold (2007) < YearRemodAdd (2008)`; 103 dòng train xây trước 1950 có `YearRemodAdd == 1950` | **Thấp–Trung bình** | Kẹp `YearsSinceRenovation = max(0, YrSold - YearRemodAdd)` và giữ quy ước pre-1950 đồng nhất |
| **DQ-05** | `SalePrice` (`skew=2.11`), `LotArea` (`skew=12.40`) | Phân phối lệch phải mạnh, đuôi nặng | **Cao** (vi phạm giả định phần dư chuẩn) | Dùng `np.log1p(SalePrice)` khi huấn luyện Linear/Ridge/Lasso (nghịch đảo về USD khi chấm); cân nhắc log1p cho `LotArea` |
| **DQ-06** | `GarageCars`/`GarageArea` (`0.88`), `TotalBsmtSF`/`1stFlrSF` (`0.85`), `GrLivArea`/`TotRmsAbvGrd` (`0.83`), `YearBuilt`/`GarageYrBlt` (`0.83`), `DistanceTo*`/`Neighborhood` | Đa cộng tuyến nội bộ cao | **Trung bình–Cao** (bất ổn hệ số Linear) | Kiểm tra VIF trong train fold, gộp `TotalFloorArea`, ưu tiên Ridge/Lasso và Tree Ensembles |
| **DQ-07** | `MSSubClass`, 7 cột phân loại lệch `≥ 95%` (`Utilities` 100%, `Street` 99.9%...) & nhóm **Rare Categories** (`n ≤ 5` như `Blueste`, `NPkVill`, `OverallQual` 1–2, nhãn hiếm ở `Exterior1st`/`SaleType`/`Condition1`) | `MSSubClass` lưu số nguyên nhưng là danh nghĩa; `Utilities` hằng số trên train; nhãn hiếm dễ rơi vào validation fold mà vắng mặt trong train fold khi CV | **Thấp–Trung bình** (có thể gây lỗi runtime khi gặp nhãn lạ ở CV/API) | Ép kiểu `MSSubClass` sang chuỗi danh nghĩa ở Module 3; loại/gộp biến gần hằng số và cấu hình `OneHotEncoder(handle_unknown="ignore")` (hoặc `min_frequency`) trong pipeline Module 4 |

---

## 6. Phụ lục — Kiểm kê & Ý nghĩa 81 Trường Dữ liệu Gốc (Ames Housing)

- **Nguồn dữ liệu gốc:** `data/raw/train.csv` (1,460 dòng × **81 trường**) và `data/raw/test.csv` (1,459 dòng × **80 trường**, không có `SalePrice`).
- **Tài liệu mô tả chuẩn:** `data/raw/data_description.txt`.

### 6.1 Định danh & Biến mục tiêu (2 trường)
| Trường | Ý nghĩa |
|---|---|
| `Id` | Mã định danh duy nhất cho từng giao dịch bất động sản (`1..1460` trong `train.csv`). |
| `SalePrice` | Giá bán thực tế của căn nhà (**USD**) — biến mục tiêu cần dự đoán. |

### 6.2 Vị trí, Quy hoạch & Thửa đất (13 trường)
| Trường | Ý nghĩa |
|---|---|
| `MSZoning` | Phân loại quy hoạch đất (dân cư mật độ thấp `RL`, trung bình `RM`, cao `RH`, thương mại `C`, nông nghiệp `A`...). |
| `LotFrontage` | Chiều dài mặt tiền tiếp giáp đường (feet). |
| `LotArea` | Diện tích lô đất (sq ft). |
| `Street` | Loại đường tiếp cận (`Pave` đường nhựa, `Grvl` đường sỏi). |
| `Alley` | Loại hẻm tiếp cận (`Pave`, `Grvl`, `NA` không có hẻm). |
| `LotShape` | Hình dạng lô đất (`Reg` vuông vắn, `IR1`–`IR3` méo nhẹ đến méo nhiều). |
| `LandContour` | Độ bằng phẳng của lô đất (`Lvl` bằng phẳng, `Bnk` dốc cao từ đường, `HLS` sườn đồi, `Low` trũng). |
| `Utilities` | Tiện ích công cộng có sẵn (điện, gas, nước, thoát nước). |
| `LotConfig` | Cấu hình vị trí lô đất (`Inside` lô trong, `Corner` lô góc, `CulDSac` đường cụt, `FR2`/`FR3` 2–3 mặt tiền). |
| `LandSlope` | Độ dốc của lô đất (`Gtl` thoai thoải, `Mod` vừa, `Sev` dốc mạnh). |
| `Neighborhood` | Khu dân cư / khu phố trong thành phố Ames (25 khu vực). |
| `Condition1` | Mức độ gần các yếu tố xung quanh (đường trục chính, đường sắt, công viên/mảng xanh...). |
| `Condition2` | Mức độ gần yếu tố xung quanh thứ hai (nếu bất động sản chịu ảnh hưởng từ 2 yếu tố trở lên). |

### 6.3 Loại hình, Kiến trúc, Chất lượng & Năm xây dựng (7 trường)
| Trường | Ý nghĩa |
|---|---|
| `MSSubClass` | Mã phân loại kiểu công trình nhà ở (1 tầng mới/cũ, 2 tầng, duplex, PUD... — **biến phân loại danh nghĩa, không phải số thứ tự**). |
| `BldgType` | Loại nhà ở (`1Fam` đơn lập, `2FmCon`, `Duplx` duplex, `TwnhsE` nhà phố đầu hồi, `TwnhsI` nhà phố giữa). |
| `HouseStyle` | Kiểu tầng (`1Story`, `1.5Fin`, `2Story`, `SFoyer`, `SLvl` lệch tầng...). |
| `OverallQual` | Đánh giá tổng thể chất lượng vật liệu và hoàn thiện (thang `1–10`). |
| `OverallCond` | Đánh giá tổng thể tình trạng hiện tại của ngôi nhà (thang `1–10`). |
| `YearBuilt` | Năm xây dựng ban đầu. |
| `YearRemodAdd` | Năm cải tạo/mở rộng gần nhất (bằng `YearBuilt` nếu chưa từng cải tạo; nhà trước 1950 chưa ghi nhận mặc định `1950`). |

### 6.4 Mái, Ngoại thất & Móng (9 trường)
| Trường | Ý nghĩa |
|---|---|
| `RoofStyle` | Kiểu dáng mái nhà (`Flat`, `Gable` mái chữ A, `Hip` mái vát, `Gambrel`, `Mansard`, `Shed`). |
| `RoofMatl` | Vật liệu lợp mái (`CompShg`, `ClyTile`, `Metal`, `WdShngl`...). |
| `Exterior1st` | Vật liệu ốp mặt ngoài chính của ngôi nhà. |
| `Exterior2nd` | Vật liệu ốp mặt ngoài phụ (nếu sử dụng nhiều hơn 1 loại vật liệu). |
| `MasVnrType` | Loại vật liệu ốp đá/gạch trang trí mặt ngoài (`BrkFace`, `Stone`, `BrkCmn`, `None`). |
| `MasVnrArea` | Diện tích phần ốp đá/gạch trang trí mặt ngoài (sq ft). |
| `ExterQual` | Chất lượng vật liệu ngoại thất (`Ex`, `Gd`, `TA`, `Fa`, `Po`). |
| `ExterCond` | Tình trạng hiện tại của ngoại thất (`Ex`, `Gd`, `TA`, `Fa`, `Po`). |
| `Foundation` | Loại móng nhà (`PConc` bê tông đổ, `CBlock` gạch block, `BrkTil`, `Slab`, `Stone`, `Wood`). |

### 6.5 Tầng hầm — Basement (11 trường)
| Trường | Ý nghĩa |
|---|---|
| `BsmtQual` | Chiều cao trần tầng hầm (`Ex`–`Po`, `NA` nếu không có tầng hầm). |
| `BsmtCond` | Tình trạng chung của tầng hầm (ẩm, nứt, lún...; `NA` nếu không có). |
| `BsmtExposure` | Mức độ mở/thoáng tường tầng hầm (`Gd`, `Av`, `Mn`, `No`, `NA`). |
| `BsmtFinType1` | Chất lượng hoàn thiện khu vực tầng hầm loại 1 (`GLQ`, `ALQ`, `BLQ`, `Rec`, `LwQ`, `Unf`, `NA`). |
| `BsmtFinSF1` | Diện tích tầng hầm đã hoàn thiện loại 1 (sq ft). |
| `BsmtFinType2` | Chất lượng hoàn thiện khu vực tầng hầm loại 2 (nếu có nhiều loại). |
| `BsmtFinSF2` | Diện tích tầng hầm đã hoàn thiện loại 2 (sq ft). |
| `BsmtUnfSF` | Diện tích tầng hầm chưa hoàn thiện (sq ft). |
| `TotalBsmtSF` | Tổng diện tích tầng hầm (`= BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF`, đơn vị: sq ft). |
| `BsmtFullBath` | Số phòng tắm đầy đủ ở tầng hầm. |
| `BsmtHalfBath` | Số phòng tắm nhỏ (không có bồn/vòi sen) ở tầng hầm. |

### 6.6 Hệ thống kỹ thuật (4 trường)
| Trường | Ý nghĩa |
|---|---|
| `Heating` | Loại hệ thống sưởi (`GasA`, `GasW`, `Floor`, `Grav`, `OthW`, `Wall`). |
| `HeatingQC` | Chất lượng và tình trạng hệ thống sưởi (`Ex`, `Gd`, `TA`, `Fa`, `Po`). |
| `CentralAir` | Có hệ thống điều hòa trung tâm hay không (`Y` có / `N` không). |
| `Electrical` | Hệ thống điện (`SBrkr` aptomat tiêu chuẩn, `FuseA`/`FuseF`/`FuseP` cầu chì, `Mix`). |

### 6.7 Diện tích sử dụng & Phòng trên mặt đất (13 trường)
| Trường | Ý nghĩa |
|---|---|
| `1stFlrSF` | Diện tích tầng 1 (sq ft). |
| `2ndFlrSF` | Diện tích tầng 2 (sq ft). |
| `LowQualFinSF` | Diện tích hoàn thiện chất lượng thấp trên các tầng (sq ft). |
| `GrLivArea` | Tổng diện tích sinh hoạt trên mặt đất (`= 1stFlrSF + 2ndFlrSF + LowQualFinSF`, đơn vị: sq ft). |
| `FullBath` | Số phòng tắm đầy đủ trên mặt đất. |
| `HalfBath` | Số phòng tắm nhỏ trên mặt đất. |
| `BedroomAbvGr` | Số phòng ngủ trên mặt đất (không tính phòng ngủ dưới tầng hầm). |
| `KitchenAbvGr` | Số nhà bếp trên mặt đất. |
| `KitchenQual` | Chất lượng nhà bếp (`Ex`, `Gd`, `TA`, `Fa`, `Po`). |
| `TotRmsAbvGrd` | Tổng số phòng trên mặt đất (không tính phòng tắm). |
| `Functional` | Mức độ công năng sử dụng của ngôi nhà (`Typ` bình thường, `Min1`/`Min2`, `Mod`, `Maj1`/`Maj2`, `Sev`, `Sal`). |
| `Fireplaces` | Số lượng lò sưởi. |
| `FireplaceQu` | Chất lượng lò sưởi (`Ex`–`Po`, `NA` nếu không có lò sưởi). |

### 6.8 Gara & Lối lái xe (8 trường)
| Trường | Ý nghĩa |
|---|---|
| `GarageType` | Vị trí/kiểu gara (`Attchd` liền nhà, `Detchd` tách rời, `BuiltIn`, `Basment`, `CarPort`, `2Types`, `NA`). |
| `GarageYrBlt` | Năm xây dựng gara (`NA` nếu không có gara). |
| `GarageFinish` | Mức độ hoàn thiện bên trong gara (`Fin` hoàn thiện, `RFn` thô, `Unf` chưa hoàn thiện, `NA`). |
| `GarageCars` | Sức chứa của gara (số lượng xe ô tô). |
| `GarageArea` | Diện tích gara (sq ft). |
| `GarageQual` | Chất lượng gara (`Ex`–`Po`, `NA`). |
| `GarageCond` | Tình trạng hiện tại của gara (`Ex`–`Po`, `NA`). |
| `PavedDrive` | Tình trạng lát cứng lối lái xe vào nhà (`Y` lát hoàn toàn, `P` một phần, `N` đường đất/sỏi). |

### 6.9 Sân, Hiên, Hồ bơi, Hàng rào & Tiện ích phụ (10 trường)
| Trường | Ý nghĩa |
|---|---|
| `WoodDeckSF` | Diện tích sàn gỗ ngoài trời (sq ft). |
| `OpenPorchSF` | Diện tích hiên mở (sq ft). |
| `EnclosedPorch` | Diện tích hiên kín (sq ft). |
| `3SsnPorch` | Diện tích hiên 3 mùa (sq ft). |
| `ScreenPorch` | Diện tích hiên có lưới chắn côn trùng (sq ft). |
| `PoolArea` | Diện tích hồ bơi (sq ft). |
| `PoolQC` | Chất lượng hồ bơi (`Ex`–`Fa`, `NA` nếu không có hồ bơi). |
| `Fence` | Chất lượng/loại hàng rào (`GdPrv`, `MnPrv`, `GdWo`, `MnWw`, `NA` nếu không có). |
| `MiscFeature` | Tiện ích phụ khác (`Elev` thang máy, `Gar2` gara thứ 2, `Shed` nhà kho, `TenC` sân tennis, `Othr`, `NA`). |
| `MiscVal` | Giá trị ước tính (USD) của tiện ích phụ `MiscFeature`. |

### 6.10 Thông tin giao dịch (4 trường)
| Trường | Ý nghĩa |
|---|---|
| `MoSold` | Tháng bán (`1–12`). |
| `YrSold` | Năm bán (`2006–2010`). |
| `SaleType` | Hình thức pháp lý/thanh toán của giao dịch (`WD` chuyển nhượng thông thường, `CWD` tiền mặt, `New` nhà mới xây, `COD`, `Con`...). |
| `SaleCondition` | Điều kiện giao dịch (`Normal` bình thường, `Abnorml` bất thường/tịch biên, `Family` nội bộ gia đình, `Partial` nhà chưa hoàn thiện...). |
