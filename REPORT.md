# Báo cáo — Kaggle S6E11: Predicting Credit Card Fraud

## 1. Tóm tắt

Bài toán phân loại nhị phân giao dịch gian lận trên 699.960 dòng huấn luyện
(11.689 dòng gian lận, **1,6699%**), 24 đặc trưng, metric **ROC-AUC**. Kết quả
tốt nhất trên private leaderboard là **AUC 0,94949** (`submission_v59_best_single_cv.csv`).

Kết luận quan trọng nhất của đồ án không phải là điểm số, mà là quan sát rằng
**đua public leaderboard làm mất điểm private**: chuỗi blend public-frontier
(steps 140–167) đạt public 0,95804 nhưng private chỉ 0,94595, trong khi stack
CV thuần (step 59) private 0,94949 với public thấp hơn. Repo này được tinh gọn
quanh đường đi tạo ra bản private cao nhất.

## 2. Dữ liệu

| | train | test |
|---|---|---|
| số dòng | 699.960 | 299.984 |
| số cột | 26 | 25 (không có `is_fraud`) |
| nhãn 1 | 11.689 (1,6699%) | — |

Nhóm đặc trưng:

- **Điểm rủi ro**: `merchant_risk_score`, `velocity_score`, `cvv_retry_count`.
- **Hành vi giao dịch**: `amount_usd`, `account_balance_usd`, `txn_count_last_24h`,
  `hours_since_last_txn`, `distance_from_home_km`.
- **Hồ sơ khách hàng**: `customer_age`, `card_age_months`, `prior_disputes`.
- **Cờ nhị phân** (6): `is_new_merchant`, `is_foreign_transaction`, `used_vpn`,
  `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`.
- **Phân loại** (5): `merchant_category`, `card_type`, `auth_method`, `channel`,
  `device_type`.

Thiết kế then chốt: **một split dùng chung cho toàn bộ mô hình**
`StratifiedKFold(5, shuffle=True, random_state=42)`, nhờ đó mọi OOF (của mình và
của các gói public) có thể stack theo hàng.

## 3. Kiến trúc

Ba tầng:

1. **Base models** (~117 mô hình của mình + ~160 mô hình public): LightGBM,
   XGBoost, CatBoost, GLM-boost (cây khởi tạo từ logit của GLM), EBM, spline GLM,
   beta-binomial / gamma-Poisson GLM, RealMLP, TabM, TabICLv2, BPE-digit,
   GPT-2 LM, MLP distill.
2. **Chuẩn hoá theo fold**: mỗi OOF được ánh xạ về rank rồi logit/probit
   **trong từng fold**, khử trôi offset giữa các fold (chênh lệch 5-fold-mean so
   với full-OOF thường ~15 điểm 1e-5).
3. **Stack**: L2 logistic trên *active manifold* → 4 ứng viên bù phi tuyến →
   blend bằng Powell tối ưu trực tiếp AUC trên 4 fold, chấm fold thứ 5 (nested
   100%) → áp offset vùng 0-fraud.

## 4. Phát hiện cấu trúc (DGP) — vùng 0-fraud

Đây là phần đóng góp thực chất ngoài việc stack:

| tầng | điều kiện | offset |
|---|---|---|
| Z1 | `merchant_risk_score < 13,1` | −8 |
| Z2 | `velocity_score ≤ 4,1` và `merchant_risk_score ≤ 20,0` | −6 |
| Z3 | sạch và `velocity_score ≤ 4,1` và `merchant_risk_score ≤ 33,8` | −4 |
| Z4 | sạch và `velocity_score ≤ 6,0` và `merchant_risk_score ≤ 25,0` | −2 |

" Sạch" = cả 6 cờ rủi ro bằng 0 **và** `cvv_retry_count = 0` **và**
`prior_disputes = 0`.

Trực giác: dưới các ngưỡng này, thực tế không có gian lận. Đẩy các dòng đó
xuống đáy bảng xếp hạng bằng offset cố định giúp "khóa sàn" AUC và dồn toàn bộ
sức phân biệt vào dải còn tranh chấp. Đây là phép biến đổi thứ hạng nên không
cần nhãn — an toàn tuyệt đối.

Tầng mở rộng `Z14` thêm nhánh thời gian/khoảng cách (dùng cho v100/v164), xem
`docs/architecture.md`.

## 5. Vì sao private khác public — bài học chính

| nhóm | public | private |
|---|---|---|
| Blend public-frontier (s167) | **0,95804** | 0,94595 |
| Stack CV thuần (v59) | 0,95293 | **0,94949** |

Public chỉ là 30% test và được công bố liên tục; blend theo nó là fit vào 30%
đó. Stack CV thuần không nhìn leaderboard, chỉ tối ưu AUC trên fold giữ lại,
nên giữ được thứ tự trên 70% còn lại. Chênh lệch 0,0035 tương đương vài trăm
bậc trong bảng 3.000+ đội.

Biểu đồ tiến trình điểm private cho thấy đường cong **bão hòa sau step 59**;
step 100–167 gần như phẳng, step 140–167 còn giảm.

## 6. Tái lập

```bash
python -m fraud.run reproduce-v59 --check
```

Lệnh này chạy lại tầng stack và **cổng kiểm chứng** so với bản gốc:
Spearman ≥ 0,99999, lệch tuyệt đối ≤ 1e-9, 299.984 dòng, id khớp thứ tự
`test.csv`. Exit code khác 0 nếu lệch. Chi tiết lấy bộ artifact 2,3 GB:
`docs/reproduction.md`.

## 7. Hạn chế

- Stack phụ thuộc tập artifact cố định (531 file, SHA256 trong
  `reference/assets_manifest.sha256`). Sinh lại 117 cặp OOF cần GPU và hàng giờ.
- Một phần điểm đến từ các gói OOF public (ghi công ở README), nên kết quả là
  "hệ sinh thái" chứ không phải một mô hình đơn.
- Vùng 0-fraud được fit trên split công khai; nếu phân phối test khác đi thì
  lợi ích của offset giảm.
- Không có bước calibration xác suất: đầu ra là rank, phù hợp AUC nhưng không
  dùng trực tiếp được cho bài toán cần xác suất.

## 8. Cấu trúc mã nguồn

```
src/fraud/common.py       U, L64, P64, per-fold transforms
src/fraud/zones.py        vùng 0-fraud + apply_4tier / apply_hierarchical_z14
src/fraud/stack.py        pool, dedup, active-manifold L2, Powell nested blend
src/fraud/io.py           load, fold dùng chung, đọc csv căn hàng
src/fraud/features.py     FE + OOF target encoding (step 3)
src/fraud/diagnostics.py  Spearman top-5%, overlap top-5k, r(T, id)
src/fraud/assets.py       manifest SHA256, verify
src/fraud/run.py          CLI: eda | baseline | reproduce-v59
```

169 script gốc nằm trong `legacy/steps_001_167.zip` để truy vết lịch sử leo
thang, không tham gia pipeline.
