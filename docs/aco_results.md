# ACO — informed variants, tuning và convergence

> **Phạm vi:** kết quả thực nghiệm ACO trên 70 scenario TEST (30 seed, budget
> 500 ms) và tuning trên TUNE split (`Data/tune_data/sample.scen`, 12 scenario).
> **Mã nguồn liên quan:** [aco.py](../src/pathfinding/algorithms/aco.py),
> [aco_informed.py](../src/pathfinding/algorithms/aco_informed.py),
> [aco_experiments.py](../scripts/aco_experiments.py).

## 1. Cấu hình

- TEST: 70 scenario (room + maze), ACO 30 seed (seed 0..29), `time_budget_ms=500`.
- TUNE: 12 scenario (3 scenario × 4 room map), 10 run/config, budget 300 ms.
- Kết quả `aco` naive lấy từ main benchmark (`results/main.csv`).
- `beta=8` được chọn sau sweep trên TUNE; các tham số còn lại giữ mặc định
  (`alpha=1.0`, `rho=0.1`, `n_ants=30`).

## 2. Kết quả trên TEST

| Variant | Family | N | Succ% | Median gap | IQR gap | Median evals |
|---|---|---:|---:|---:|---:|---:|
| ACO naive (beta=2.5) | room | 1200 | 2.5 | 0.0994* | – | 0 |
| ACO naive (beta=2.5) | maze | 900 | 0.0 | n/a | – | 0 |
| Informed Dijkstra (beta=2.5) | room | 1200 | 71.3 | 0.2575 | 0.1202 | 11 |
| Informed Dijkstra (beta=2.5) | maze | 900 | 77.7 | 0.3323 | 0.0556 | 11 |
| Informed Dijkstra (beta=8) | room | 1200 | **100.0** | **0.0022** | 0.0036 | 79 |
| Informed Dijkstra (beta=8) | maze | 900 | **96.7** | **0.0045** | 0.0068 | 32.5 |
| Informed octile (beta=8) | room | 1200 | 31.9 | 1.6655 | 2.9986 | 0 |
| Informed octile (beta=8) | maze | 900 | 3.3 | 6.0974 | 0.7765 | 0 |

\* Gap của naive ACO chỉ tính trên các run thành công (30 run ở room).

**Kết luận:** với cùng budget và beta=8, Dijkstra potential vượt trội hoàn
toàn so với octile potential. Với Dijkstra potential, chỉ còn fail ở
`maze512-1-0` scenario 9 (30/30 run); các scenario khác đều 100% thành công.
Dijkstra potential cần thêm khoảng 2 MiB cho mảng cost-to-go (xem
[peak_memory.md](peak_memory.md)).

## 3. Sweep trên TUNE (beta là tham số quan trọng nhất)

| Param | Values | Success% | Median gap |
|---|---|---:|---:|
| beta | 1 / 2.5 / 5 / 8 | 31.7 / 78.3 / 100 / 100 | 0.8471 / 0.2216 / 0.0275 / 0.0005 |
| alpha | 0.5 / 1 / 2 | 78.3 / 78.3 / 78.3 | 0.2559 / 0.2195 / 0.1782 |
| rho | 0.05 / 0.1 / 0.3 | 78.3 / 78.3 / 78.3 | 0.2292 / 0.2195 / 0.1799 |
| n_ants | 10 / 30 / 50 | 78.3 / 78.3 / 78.3 | 0.1384 / 0.2225 / 0.2535 |

Các sweep alpha/rho/n_ants dùng `beta=2.5` mặc định; riêng beta sweep thay đổi
beta. Chi tiết trong `results/aco/sweep/*.csv`.

## 4. Convergence curve

Trên `16room_000`, scenario 0 (10 run, budget 500 ms):
- ACO naive: **0/10** run thành công.
- Informed Dijkstra: **10/10**, median gap **0.0178**.

Dữ liệu best-so-far theo iteration: `results/aco/curves/16room_000_0.json`;
bản CSV đã flatten để đưa vào report:
`results/final/aco_curves_16room_000_0.csv`.

## 5. Tái lập

```bash
# Tuned informed Dijkstra (TEST)
PYTHONPATH=src python3 scripts/aco_experiments.py main \
  --algos aco-informed-dijkstra --runs 30 --budget-ms 500 --beta 8 \
  --split test --out results/aco/dijkstra_beta8/main.csv

# Informed octile (TEST)
PYTHONPATH=src python3 scripts/aco_experiments.py main \
  --algos aco-informed-octile --runs 30 --budget-ms 500 --beta 8 \
  --split test --out results/aco/octile_beta8/main.csv
```
