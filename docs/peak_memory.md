# Peak memory của các thuật toán

> **Mục tiêu:** bổ sung yêu cầu README §9.7 (record peak memory).
> **Script:** [memory_probe.py](../scripts/memory_probe.py).
> Ngoài ra `env.json` của mọi benchmark hiện đã có trường `peak_rss_mb`.

## 1. Phương pháp

- Mỗi phép đo chạy trong **một Python subprocess riêng**; sau khi solve đọc
  `resource.getrusage(RUSAGE_SELF).ru_maxrss` (peak RSS).
- Baseline: subprocess load cùng map/scenario, import cùng các module và
  thuật toán nhưng không solve. `added_peak_mb = max(0, peak - baseline)`.
- Đo trên scenario 0 của 7 map MovingAI (room + maze); báo cáo median.
- Cấu hình ACO: budget 500 ms; informed variants dùng `beta=8`.

## 2. Kết quả (median trên 7 map)

| Algorithm | Peak RSS (MiB) | Added vs baseline (MiB) | Median runtime (ms) |
|---|---:|---:|---:|
| A* | 19.4 | 0.2 | 14.2 |
| Theta* | 19.4 | 0.2 | 54.0 |
| JPS | 19.2 | 0.0 | 3.6 |
| ACO naive | 19.2 | 0.0 | 500.3 |
| ACO informed Dijkstra | **21.1** | **2.0** | 500.7 |
| ACO informed octile | 19.2 | 0.1 | 502.0 |

## 3. Nhận xét

- Baseline interpreter + map chiếm ~19 MiB; giải thuật deterministic gần như
  không làm tăng peak RSS đo được.
- Informed Dijkstra tốn thêm ~2 MiB đúng bằng mảng cost-to-go
  `array('d')` kích thước 512×512×8 byte ≈ 2 MiB. Đây là chi phí bộ nhớ của
  bước preprocessing Dijkstra; informed octile không cần mảng này.
- Các chênh lệch nhỏ (0.0–0.2 MiB) nằm trong nhiễu đo của peak RSS.

## 4. Tái lập

```bash
PYTHONPATH=src python3 scripts/memory_probe.py \
  --algos astar thetastar jps aco aco-informed-dijkstra aco-informed-octile \
  --out-dir results/memory
```

Output: `results/memory/memory_probe.csv`, `summary.json`, `env.json`.
