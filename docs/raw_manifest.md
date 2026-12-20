# Raw Data Manifest

- **Source:** Kaggle Competition — *House Prices: Advanced Regression Techniques* (`https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data`)
- **Download Date:** 2026-12-20
- **Usage / License Notes:** Downloaded via Kaggle CLI under competition rules for academic course project (*Business Analytics*). Raw files in `data/raw/` are strictly **immutable**.

## File Inventory & Integrity Hashes (SHA-256)

| File | Size (bytes) | Rows × Cols | SHA-256 | Notes |
|---|---:|---:|---|---|
| `data/raw/train.csv` | 460,676 | 1,460 × 81 | `1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41` | Historical sales (2006-01 to 2010-07); `Id` unique; `SalePrice > 0` |
| `data/raw/test.csv` | 451,405 | 1,459 × 80 | `8fdd3d829d4d986b58f845c9553b225e67dd8383624d90fb6ca1d4bed5798c1e` | Unlabelled property records (no `SalePrice`); never used for scored evaluation |
| `data/raw/sample_submission.csv` | 31,939 | 1,459 × 2 | `f19e99699b925aa3085c8d2ae43c62f15fbcd35e4a953b98025f8392c3ffa807` | Competition submission format reference |
| `data/raw/data_description.txt` | 13,370 | — | `356a4670aa688afa8ba44b1365b633fbbac2DAE535FE4638532630607D64070D` | Official Ames Housing feature documentation |

## Schema Verification Summary
- **Grain (`train.csv`):** One historical residential sale record per `Id` in Ames, Iowa (`YrSold` 2006–2010, `MoSold` 1–12).
- **Primary Key:** `Id` is 100% unique (1,460 distinct values in `train.csv`; 1,459 distinct values in `test.csv`).
- **Target:** `SalePrice` present only in `train.csv`, strictly positive (`min = $34,900`, `max = $755,000`).
- **Neighborhoods:** 25 distinct categories shared across `train.csv` and `test.csv`.
