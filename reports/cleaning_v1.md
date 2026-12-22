# Module 3 — Báo cáo Data Cleaning (`clean_version 1.0.0`)

- **Dự án:** House Price Prediction for a Real Estate Listing Platform (*HomeValue Analytics*)
- **Notebook thực thi:** `notebooks/03_cleaning.ipynb` (chạy trọn vẹn, 0 lỗi, mọi kiểm tra PASS)
- **Code:** `src/clean_data.py` · **Test:** `tests/test_cleaning.py` (12/12 pass)
- **Đầu vào:** `data/processed/merged_data.csv` (`v1.2.0`, 1,460 × 88) & `data/processed/split_manifest.csv` (`v1.0.0`)
- **Đầu ra:** `data/processed/clean_data.csv` (1,458 × 89) · `data/processed/clean_metadata.json` · `docs/cleaning_audit_log.csv` · `reports/cleaning/*.csv` · `reports/figures/clean_0*.png`
- **Bảng quy tắc chi tiết:** `docs/cleaning_rules.md`

---

## 1. Mục tiêu & nguyên tắc

Đề bài yêu cầu Module 3: *xử lý giá trị thiếu, trùng lặp, nhãn phân loại không thống nhất (ví dụ tên loại nhà); xử lý ngoại lai (diện tích/giá bất hợp lý, lỗi nhập liệu); ghi lại mọi quyết định với so sánh trước/sau.*

Quy trình theo 6 bước làm sạch có hệ thống của Ch4.2 (profile → định nghĩa quy tắc → áp dụng → kiểm tra → ghi audit trail → bàn giao), với 4 nguyên tắc chống rò rỉ:

1. **Không ghi đè dữ liệu gốc**; `SalePrice` không bao giờ bị sửa.
2. **Chỉ quy tắc tất định theo dòng** cho mọi partition — cùng một hàm `standardize_rows()` sẽ được API dùng lại để dữ liệu lúc predict giống hệt lúc train.
3. **Không "học" gì từ dữ liệu ở bước này.** Impute median/mode, encoding, scaling, gộp nhãn hiếm thuộc pipeline Module 4 và được fit trong từng train fold — nếu impute trên toàn bộ 1,460 dòng, thông tin của test/calibration sẽ rò vào train.
4. **Chỉ loại ngoại lai trong `train`** — calibration/test/replay phải giữ nguyên để đánh giá phản ánh dữ liệu thực tế mô hình sẽ gặp.

## 2. Hồ sơ chất lượng trước làm sạch

| Chiều chất lượng (Ch4.1) | Kiểm tra | Trước | Sau |
|---|---|---:|---:|
| Completeness | Số ô thiếu | 7,829 | 265 |
| Uniqueness | Trùng `Id` / trùng toàn dòng | 0 / 0 | 0 / 0 |
| Validity | Diện tích âm | 0 | 0 |
| Consistency | Nhãn không thống nhất | 241 | 0 |
| Consistency | `MasVnrType` vs `MasVnrArea` mâu thuẫn | 7 | 0 (+3 "không rõ loại") |
| Timeliness / chronology | `YearRemodAdd > YrSold` | 1 (Id 524) | 0 |
| Accuracy (outlier) | Giao dịch bất hợp lý trong train | 2 | 0 |

Nguồn số liệu: `reports/cleaning/missing_before_after.csv`, `label_changes.csv`, notebook §1 và §7.

## 3. Các quyết định làm sạch

### 3.1 Giá trị thiếu — phân biệt "vắng mặt cấu trúc" và "thiếu thật"

Trong Ames Housing, `NA` ở phần lớn cột **không phải dữ liệu bị mất** mà nghĩa là nhà *không có* đặc điểm đó (không tầng hầm, không gara, không hồ bơi…). Xoá các dòng này sẽ mất gần hết dữ liệu (`PoolQC` thiếu 99.5%), còn impute bằng mode sẽ "bịa" ra một hồ bơi chất lượng `Gd` cho nhà không có hồ bơi.

| Loại | Cột | Xử lý | Lý do |
|---|---|---|---|
| Vắng mặt cấu trúc (C04) | `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`, `Bsmt*`, `MasVnrType`, `RenovationLevel` | → `Absent`, **chỉ khi** chỉ báo tương ứng bằng 0 (`PoolArea`, `GarageArea`, `TotalBsmtSF`, `Fireplaces`, `MasVnrArea`, `RenovationCount`) | Đúng nghĩa nghiệp vụ; giữ thông tin "không có" làm tín hiệu giá |
| Số đi kèm (C05) | `MasVnrArea` (8), `GarageYrBlt` (81) | `0`; `YearBuilt` + cờ `HasGarage` | Điền `GarageYrBlt = 0` tạo ngoại lai 2,000 năm và phá hệ số tuyến tính (EDA DQ-01) |
| Thiếu thật (C11) | `LotFrontage` (259), `MasVnrType` (3), `BsmtExposure` (1), `BsmtFinType2` (1), `Electrical` (1) | **Giữ NaN**, ghi log, impute trong pipeline Module 4 | Nhà *có* tầng hầm/veneer/mặt tiền nhưng không ghi giá trị → cần ước lượng, và ước lượng phải fit trên train fold |

Kiểm tra chéo: sau làm sạch, `BsmtQual == Absent` ⇔ `TotalBsmtSF == 0`, `GarageType == Absent` ⇔ `GarageArea == 0`, `PoolQC == Absent` ⇔ `PoolArea == 0`, `RenovationLevel == Absent` ⇔ `RenovationCount == 0` — đúng 100% (test `test_structural_absence_consistent`).

**Vì sao dùng `Absent` thay cho `None`:** `pandas.read_csv` mặc định đọc chuỗi `"None"` và `"NA"` thành NaN. Trong `merged_data.csv`, `RenovationLevel` chỉ còn 530/1,460 giá trị nếu đọc theo mặc định. Dùng `Absent` giúp mọi thành viên đọc file bằng `pd.read_csv()` thông thường mà không mất dữ liệu (test `test_plain_read_csv_round_trip`).

![Missing before/after](figures/clean_01_missing_before_after.png)

### 3.2 Nhãn phân loại không thống nhất (C02)

| Cột | Trước | Sau | Số dòng |
|---|---|---|---:|
| `MSZoning` | `C (all)` | `C` | 10 |
| `BldgType` | `2fmCon` / `Duplex` / `Twnhs` | `2FmCon` / `Duplx` / `TwnhsI` | 31 / 52 / 43 |
| `Exterior2nd` | `Wd Shng` / `CmentBd` / `Brk Cmn` | `WdShing` / `CemntBd` / `BrkComm` | 38 / 60 / 7 |

`BldgType` (loại hình nhà) chính là ví dụ *property type naming* trong đề: dữ liệu dùng tên khác với từ điển chính thức. `Exterior2nd` viết cùng một vật liệu khác với `Exterior1st`; nếu không chuẩn hoá, one-hot encoding sẽ coi `WdShing` và `Wd Shng` là hai vật liệu khác nhau và không tạo được feature "hai lớp ngoại thất giống nhau" ở Module 4. `MSSubClass` (mã loại nhà dạng số) được đổi thành chuỗi `SC20`, `SC60`… để không bị coi là biến liên tục (C03).

![Label standardization](figures/clean_02_label_standardization.png)

### 3.3 Mâu thuẫn logic (C06, C07)

| Id | Partition | Vấn đề | Xử lý |
|---|---|---|---|
| 689, 1242 | train, calibration | Có loại veneer (`BrkFace`, `Stone`) nhưng diện tích = 0 | Loại → `Absent` |
| 774, 1231 | train, test | Không có loại, diện tích = 1 sqft (nhiễu nhập liệu) | Diện tích → 0, loại → `Absent` |
| 625, 1301, 1335 | test, test, train | Diện tích 288–344 sqft nhưng không ghi loại | Giữ NaN — có veneer thật, chỉ thiếu loại → impute Module 4 |
| 524 | train | `YearRemodAdd = 2008 > YrSold = 2007` | Kẹp `YearRemodAdd = 2007` (sau đó dòng này cũng bị loại ở C10) |
| 166 dòng | mọi partition | Xây trước 1950, ghi cải tạo đúng năm 1950 (quy ước của sở dữ liệu Ames) | Giữ giá trị, thêm cờ `RemodYearCensored = 1` để Module 4 không hiểu nhầm là "mới cải tạo năm 1950" |

### 3.4 Ngoại lai (C10)

| Id | GrLivArea | SalePrice | SaleCondition | Quyết định |
|---|---:|---:|---|---|
| 524 | 4,676 sqft | $184,750 | Partial | **Loại khỏi train** |
| 1299 | 5,642 sqft | $160,000 | Partial | **Loại khỏi train** |
| 692 | 4,316 sqft | $755,000 | Normal | Giữ — nhà siêu sang thật |
| 1183 | 4,476 sqft | $745,000 | Abnorml | Giữ — nhà siêu sang thật |

Hai căn bị loại có diện tích lớn nhất bộ dữ liệu nhưng giá chỉ ngang mức trung bình của tập train (~$181k), đều là giao dịch `Partial` (nhà mới chưa hoàn thiện), nên không đại diện cho giá thị trường mà nền tảng cần ước tính. Quy tắc viết dưới dạng điều kiện (`GrLivArea > 4000 and SalePrice < 300000`) chứ không hard-code Id, và chỉ áp dụng cho train. Không có dòng held-out nào thoả điều kiện, nên không có ngoại lệ nào phải giữ lại.

| Train | n | Mean | Median | Skew | r(GrLivArea, SalePrice) | Hệ số OLS |
|---|---:|---:|---:|---:|---:|---:|
| Trước | 874 | $181,343 | $163,700 | 2.114 | 0.707 | 106 USD/sqft |
| Sau | 872 | $181,364 | $163,700 | 2.111 | **0.750** | **119 USD/sqft** |

Chỉ 2 dòng (0.23% train) nhưng làm lệch hệ số giá–diện tích khoảng 11%. Giá trị lớn khác (`LotArea` 215,245 sqft, `LotFrontage` 313 ft) là lô đất nông thôn hợp lý → chỉ gắn cờ, không xoá. `SalePrice` vẫn lệch phải (skew 2.11) — đây là đặc tính phân phối, không phải lỗi, nên xử lý bằng `log1p` ở Module 4 chứ không cắt bỏ.

![Outliers before/after](figures/clean_03_outliers_before_after.png)

### 3.5 Cột gần hằng số & trùng lặp (C08, C09)

- `Utilities`: 100% `AllPub` trên train (chỉ Id 945 ở calibration là `NoSeWa`) → bỏ cột, vì không mang thông tin cho mô hình. Các cột lệch ≥ 95% khác (`Street`, `Condition2`, `RoofMatl`, `Heating`, `PoolArea`…) **không bỏ ở đây**; Module 4 quyết định bằng feature selection trong fold.
- Trùng lặp: 0 dòng trùng `Id`, 0 dòng trùng toàn bộ thuộc tính → không cần xử lý (đã kiểm tra, có log).

## 4. Kiểm tra sau làm sạch

| Kiểm tra | Kết quả |
|---|---|
| `Id` duy nhất; 1,458 dòng; calibration/test/replay giữ nguyên 187/187/212 | PASS |
| `SalePrice` của mọi dòng còn lại trùng khớp bản gốc | PASS |
| NaN chỉ còn ở 5 cột hoãn impute (C11) | PASS |
| Không còn token `None` / `NA` / `nan` | PASS |
| Đọc lại bằng `pd.read_csv` mặc định không mất nhãn | PASS |
| `Absent` nhất quán với diện tích/số lượng tương ứng | PASS |
| Không còn `YearRemodAdd > YrSold` | PASS |
| Chạy lại cho kết quả giống hệt (tất định) | PASS |
| `standardize_rows()` chạy được trên 1 dòng kiểu request API | PASS |
| Audit log khớp giá trị gốc (kiểm tra mẫu 200 ô) | PASS |

Lệnh tái lập: `python src/clean_data.py` rồi `python -m pytest tests/test_cleaning.py`.

## 5. Bàn giao cho Module 4–7

- **Dữ liệu:** `data/processed/clean_data.csv` + join `split_manifest.csv` theo `Id`; **chỉ fit trên `partition == "train"`** (872 dòng).
- **Pipeline Module 4 cần làm:**
  - Impute `LotFrontage` (median theo `Neighborhood`), mode cho `MasVnrType` / `BsmtExposure` / `BsmtFinType2` / `Electrical` — trong train fold.
  - `OneHotEncoder(handle_unknown="ignore")` (hoặc `min_frequency`) cho nhãn hiếm; ordinal `Absent < Po < Fa < TA < Gd < Ex` cho các cột chất lượng.
  - `log1p(SalePrice)` cho mô hình tuyến tính; VIF cho `GarageCars/GarageArea`, `TotalBsmtSF/1stFlrSF`, `GrLivArea/TotRmsAbvGrd`, `YearBuilt/GarageYrBlt`.
  - Loại khỏi predictor: `Id`, `SalePrice`, `DaysOnMarket`, và `PricePerSqm` nếu có tạo.
- **Feature mới đã có sẵn:** `HasGarage`, `RemodYearCensored`.
- **Module 6–7:** gọi `standardize_rows()` cho request API và batch replay trước khi predict.

## 6. Hạn chế

- Ngưỡng ngoại lai C10 dựa trên phát hiện EDA ở train; đây là đánh giá nghiệp vụ (giao dịch `Partial` bất thường), không phải kiểm định thống kê.
- Ánh xạ C05 `GarageYrBlt = YearBuilt` là quy ước cho nhà không gara; mô hình nên dùng kèm `HasGarage` hoặc bỏ `GarageYrBlt` do cộng tuyến cao với `YearBuilt` (r = 0.83).
- 3 dòng veneer "có diện tích, không rõ loại" và 259 dòng thiếu `LotFrontage` vẫn phụ thuộc chất lượng impute ở Module 4.
