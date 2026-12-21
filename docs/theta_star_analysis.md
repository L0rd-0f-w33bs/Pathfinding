# Theta* — phản ví dụ về tính tối ưu và LOS bảo thủ

> **Môn học:** Giải thuật Nâng cao (`CO5115`) — Chủ đề 4: *Metaheuristics vs Heuristic Search*  
> **Phạm vi:** phản ví dụ cho thấy Theta* không đảm bảo tối ưu; giải thích vai trò của
> quy tắc **supercover LOS bảo thủ**.  
> **Mã nguồn liên quan:** [theta_star.py](../src/pathfinding/algorithms/theta_star.py),
> [los.py](../src/pathfinding/los.py), [validation.py](../src/pathfinding/validation.py).

---

## 1. Phản ví dụ nhỏ nhất

Xét lưới \(3 \times 3\), ô \((0,0)\) là vật cản, start \(s=(1,0)\), goal \(g=(0,1)\):

```text
@..
...
...
```

- \(s=(1,0)\), \(g=(0,1)\), hai ô đều đi được.
- Đoạn thẳng từ \(s\) đến \(g\) là một bước chéo \((1,0)\to(0,1)\), dài
  \(\sqrt{2}\approx1.414\).
- Tuy nhiên đoạn này đi qua đúng góc của ô vật cản \((0,0)\). Quy tắc
  **no-corner-cutting** của dự án cấm bước chéo khi một trong hai ô kề cạnh
  bị chặn; LOS supercover cũng từ chối đoạn này.

Vì vậy đường hợp lệ theo mô hình của dự án là

\[
(1,0)\to(1,1)\to(0,1), \qquad \text{chi phí}=1+1=2.
\]

## 2. Kết quả chạy trên code hiện tại

```python
from pathfinding.grid import parse_movingai_map
from pathfinding.algorithms import AStar, ThetaStar

grid = parse_movingai_map(
    "type octile\nheight 3\nwidth 3\nmap\n@..\n...\n...\n"
)
start, goal = (1, 0), (0, 1)

print(AStar().solve(grid, start, goal).cost)                        # 2.0
print(ThetaStar().solve(grid, start, goal).cost)                    # 2.0
print(ThetaStar(los_strategy="bresenham").solve(grid, start, goal).cost)  # 1.41421356
```

- `ThetaStar` (supercover, mặc định) trả về đường vòng qua \((1,1)\), chi phí
  \(2.0\) — bằng A* grid.
- Biến thể ablation `los_strategy="bresenham"` chấp nhận đoạn chéo cắt góc và
  trả về chi phí \(\sqrt{2}\).

Trong mô hình **có no-corner-cutting** của dự án, đường chéo cắt góc là không
hợp lệ. Counterexample ở đây nằm ở khía cạnh tối ưu của không gian any-angle
nếu LOS không bảo thủ: tồn tại một đoạn thẳng ngắn hơn (\(\sqrt{2}\) so với
\(2.0\)), nhưng quy tắc supercover bảo thủ đã loại nó.

## 3. Ý nghĩa

1. **Theta* không tối ưu trong không gian any-angle.** Theta* chỉ xét shortcut
   giữa `parent[s]` và `s'`; nó không duyệt toàn bộ các đoạn LOS khả thi và
   dùng tập `closed` không mở lại. Vì vậy nó có thể bỏ lỡ đường ngắn hơn.
2. **LOS bảo thủ có thể loại mất đường tối ưu.** Quy tắc supercover bảo thủ là
   một phần có chủ đích của mô hình no-corner-cutting (README §7.2). Hệ quả là
   ngay cả khi một đoạn thẳng hình học tồn tại, nó vẫn có thể bị từ chối nếu
   chạm góc vật cản.
3. **Không phải bug.** Với mô hình của dự án, Theta* trả về \(2.0\) là hợp lệ;
   nếu Theta* trả về chi phí lớn hơn A* trên một map khác thì cũng có thể là
   hệ quả của LOS bảo thủ, không nhất thiết là lỗi cài đặt (README §7.2).

## 4. Tái lập nhanh

```bash
PYTHONPATH=src python3 - <<'PY'
from pathfinding.grid import parse_movingai_map
from pathfinding.algorithms import AStar, ThetaStar

grid = parse_movingai_map("type octile\nheight 3\nwidth 3\nmap\n@..\n...\n...\n")
s, g = (1, 0), (0, 1)
print("supercover LOS:", ThetaStar().solve(grid, s, g).cost)
print("bresenham (ablation):", ThetaStar(los_strategy="bresenham").solve(grid, s, g).cost)
print("A*:", AStar().solve(grid, s, g).cost)
PY
```
