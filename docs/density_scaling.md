# Scaling theo obstacle density

> **Mục tiêu:** đáp ứng README §9.5 — đo runtime và số node mở rộng theo mật
> độ vật cản. **Script:** [density_scaling.py](../scripts/density_scaling.py).

## 1. Thiết kế

- Lưới tổng hợp 64×64, mật độ vật cản chính xác 5%, 10%, 20%, 30%, 40%
  (số ô `@` = `round(density * width * height)`).
- Mỗi mật độ: 30 replicate; mỗi replicate sinh một map mới, chọn ngẫu nhiên
  start và goal **cùng thành phần liên thông 8-hướng** để A* chắc chắn tìm được
  đường.
- Chạy A*, Theta*, JPS (deterministic) trên cùng map/cặp start-goal.
  ACO không nằm trong thí nghiệm này vì runtime bị chặn bởi budget và ACO
  không có metric `expanded` (README §7.4).
- Đo `runtime_ms` (search loop), `expanded`, cost và gap so với A*.

## 2. Kết quả (median)

| Density | Algorithm | Success | Median time (ms) | Median expanded | Median gap |
|---:|---|---:|---:|---:|---:|
| 0.05 | A* | 100% | 0.646 | 75.5 | 0.0000 |
| 0.05 | Theta* | 100% | 3.813 | 73.5 | -0.0579 |
| 0.05 | JPS | 100% | 0.395 | 23.0 | 0.0000 |
| 0.10 | A* | 100% | 0.728 | 82.0 | 0.0000 |
| 0.10 | Theta* | 100% | 3.540 | 133.5 | -0.0516 |
| 0.10 | JPS | 100% | 0.403 | 37.0 | 0.0000 |
| 0.20 | A* | 100% | 1.000 | 143.0 | 0.0000 |
| 0.20 | Theta* | 100% | 3.079 | 167.0 | -0.0466 |
| 0.20 | JPS | 100% | 0.506 | 61.5 | 0.0000 |
| 0.30 | A* | 100% | 1.635 | 298.5 | 0.0000 |
| 0.30 | Theta* | 100% | 4.140 | 307.0 | -0.0342 |
| 0.30 | JPS | 100% | 0.852 | 115.0 | 0.0000 |
| 0.40 | A* | 100% | 0.371 | 48.0 | 0.0000 |
| 0.40 | Theta* | 100% | 0.772 | 51.0 | -0.0277 |
| 0.40 | JPS | 100% | 0.173 | 20.0 | 0.0000 |

## 3. Nhận xét

- Từ 5% → 30%, runtime và expanded của cả ba thuật toán tăng theo mật độ vật
  cản; JPS luôn nhanh nhất và mở rộng ít node nhất.
- Tại 40% số liệu giảm mạnh trở lại, **không phải do thuật toán nhanh hơn**:
  mật độ gần ngưỡng percolation làm map bị phân mảnh, thành phần liên thông
  chứa start-goal nhỏ hơn, do đó median cost của A* giảm từ ~40 xuống ~19.
  Đây là lý do slope log-log trên toàn bộ 5 mức density bị méo (A* runtime
  slope ≈ 0.06; Theta* và JPS có slope âm nhẹ).
- Vì vậy khi báo cáo, nên diễn giải scaling theo density cùng với độ dài
  đường tối ưu (hoặc cố định độ dài đường), không chỉ một tham số density.

## 4. Tái lập

```bash
PYTHONPATH=src python3 scripts/density_scaling.py \
  --width 64 --height 64 \
  --densities 0.05 0.1 0.2 0.3 0.4 \
  --replicates 30 --seed 0 --out-dir results/density
```

Output: `results/density/density_scaling.csv`, `summary.json`, `env.json`.
