# Cleaning Rules — Module 3 (`clean_version 1.0.0`)

- **Code:** `src/clean_data.py` (chạy: `python src/clean_data.py`)
- **Input:** `data/processed/merged_data.csv` (generator `v1.2.0`, 1,460 × 88) + `data/processed/split_manifest.csv` (`v1.0.0`)
- **Output:** `data/processed/clean_data.csv` (1,458 × 89), `data/processed/clean_metadata.json` (hash, số dòng, tóm tắt)
- **Audit trail:** `docs/cleaning_audit_log.csv` — mỗi ô bị sửa / dòng bị bỏ / cột bị bỏ / giá trị thiếu được hoãn là một dòng (`Id, column, action, old_value, new_value, rule_id, note`)
- **Nguồn phát hiện:** `reports/eda_v1.md` §5.2 (DQ-01 … DQ-07) và khảo sát lại trên toàn bộ merged data

## Nguyên tắc

1. **Không ghi đè** `data/raw/`, `data/synthetic/`, `merged_data.csv`. `SalePrice` không bao giờ bị sửa.
2. **Quy tắc tất định theo từng dòng** (C01–C07) áp dụng như nhau cho mọi partition và tái sử dụng được ở API qua `standardize_rows()`. Không có bước nào "học" từ dữ liệu.
3. **Learned cleaning** (impute median/mode, encoding, scaling, gộp nhãn hiếm, chọn feature) **không làm ở đây** mà để trong pipeline Module 4, fit trong từng train fold (`DATA_MODEL_CONTRACT.md` §4–5).
4. **Loại dòng ngoại lai chỉ trong `train`**; calibration / test / replay giữ nguyên.
5. Token cho "không có đặc điểm này" là **`Absent`** — không dùng `None`/`NA` vì `pandas.read_csv` mặc định đọc thành NaN.

## Quy tắc

| Rule | Vấn đề | Quy tắc | Phạm vi | Số bản ghi | Liên kết EDA |
|---|---|---|---|---:|---|
| **C01** | Khoảng trắng thừa ở text | `str.strip()` mọi cột text | mọi partition | 0 | — |
| **C02** | Nhãn không thống nhất (đề bài: *property type naming*) | Đưa về mã chính thức trong `data_description.txt`: `MSZoning` `C (all)`→`C`; `BldgType` `2fmCon`→`2FmCon`, `Duplex`→`Duplx`, `Twnhs`→`TwnhsI`; `Exterior2nd` `Wd Shng`→`WdShing`, `CmentBd`→`CemntBd`, `Brk Cmn`→`BrkComm` (cùng vật liệu với `Exterior1st`) | mọi partition | 241 ô | mới |
| **C03** | `MSSubClass` là mã danh nghĩa lưu dạng số | `20` → `SC20` (giữ được kiểu chuỗi khi đọc lại CSV) | mọi partition | cả cột | DQ-07 |
| **C04** | NA là **vắng mặt cấu trúc** | → `Absent` khi chỉ báo đúng: `Bsmt*` khi `TotalBsmtSF==0`; `Garage*` khi `GarageArea==0`; `FireplaceQu` khi `Fireplaces==0`; `PoolQC` khi `PoolArea==0`; `Alley`, `Fence`, `MiscFeature` luôn; `MasVnrType` khi `MasVnrArea==0`; `RenovationLevel` `"None"`→`Absent` (`RenovationCount==0`) | mọi partition | 8,405 ô | DQ-01 |
| **C05** | Số liệu đi kèm vắng mặt | `MasVnrArea` NaN (cả loại cũng NaN) → `0`; `GarageYrBlt` NaN (không gara) → `YearBuilt` + thêm cờ **`HasGarage`** (không điền 0 vì tạo ngoại lai 2,000 năm) | mọi partition | 89 ô | DQ-01, DQ-02 |
| **C06** | Mâu thuẫn veneer | Có loại nhưng `MasVnrArea==0` → loại = `Absent` (Id 689, 1242); không có loại và diện tích ≤ 1 sqft → diện tích = 0 (Id 774, 1231) | mọi partition | 4 ô | mới |
| **C07** | Trình tự thời gian | `YearRemodAdd > YrSold` → kẹp về `YrSold` (Id 524). Thêm cờ **`RemodYearCensored`** = xây trước 1950 và `YearRemodAdd==1950` (quy ước Ames, 166 dòng) — giữ nguyên giá trị | mọi partition | 1 ô | DQ-04 |
| **C08** | Cột gần hằng số | Bỏ `Utilities` (100% `AllPub` trên train; chỉ Id 945 ở calibration là `NoSeWa`). Các cột lệch khác (`Street`, `Condition2`, `RoofMatl`, `Heating`…) **để Module 4** quyết định bằng feature selection | cột | 1 cột | DQ-07 |
| **C09** | Trùng lặp | Bỏ dòng trùng hoàn toàn (trừ `Id`) | mọi partition | 0 | — |
| **C10** | Ngoại lai bất hợp lý | `GrLivArea > 4000 and SalePrice < 300000` → bỏ dòng **chỉ trong train**: Id 524, 1299 (đều là `Partial` — nhà mới chưa hoàn thiện). Giữ 2 căn siêu sang thật Id 692, 1183. Không có dòng held-out nào thoả điều kiện | **chỉ train** | 2 dòng | DQ-03 |
| **C11** | NA là **thiếu thật** | Giữ NaN, ghi log, impute trong pipeline Module 4: `LotFrontage` (259), `MasVnrType` (3: Id 625, 1301, 1335 — có diện tích nhưng không ghi loại), `BsmtExposure` (Id 949), `BsmtFinType2` (Id 333), `Electrical` (Id 1380) | ghi log | 265 | DQ-02 |
| **F01** | Chỉ gắn cờ | `MiscFeature` có nhưng `MiscVal==0` (Id 874, 1201); `LotArea` 215,245 sqft, `LotFrontage` 313 ft là lô đất nông thôn hợp lý → **không sửa** | — | 2 | — |

## Kết quả

| | Trước | Sau |
|---|---:|---:|
| Số dòng | 1,460 | 1,458 (train 874 → 872; calibration 187, test 187, replay 212 giữ nguyên) |
| Số cột | 88 | 89 (− `Utilities`; + `HasGarage`, `RemodYearCensored`) |
| Ô thiếu | 7,829 | 265 (chỉ ở 5 cột C11) |
| Nhãn không thống nhất | 241 | 0 |
| Mâu thuẫn veneer / thời gian | 7 / 1 | 0 / 0 (3 dòng veneer "không rõ loại" giữ NaN) |

## Cách dùng ở module sau

```python
from src.clean_data import load_clean_data, standardize_rows   # hoặc sys.path.insert(0, "src")
df = load_clean_data()                         # hoặc pd.read_csv("data/processed/clean_data.csv")
manifest = pd.read_csv("data/processed/split_manifest.csv")
train = df.merge(manifest[["Id", "partition"]], on="Id").query("partition == 'train'")
```

- API (Module 6) và replay (Module 7): gọi `standardize_rows(raw_batch)` trước khi đưa vào pipeline — cùng nhãn, cùng kiểu với lúc train; hàm này không bao giờ bỏ dòng.
- Thang ordinal gợi ý cho các cột chất lượng: `Absent < Po < Fa < TA < Gd < Ex`.
- Kiểm thử: `python -m pytest tests/test_cleaning.py` (12 test).
