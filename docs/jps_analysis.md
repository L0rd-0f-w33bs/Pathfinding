# Phân tích & Cài đặt Jump Point Search (JPS) — Phần 4

> **Môn học:** Giải thuật Nâng cao (`CO5115`) — Chủ đề 4: *Metaheuristics vs Heuristic Search*  
> **Phạm vi phần 4:** Nghiên cứu pruning, jump points và điều kiện đảm bảo tính tối ưu; cài đặt JPS (8 hướng, octile heuristic, **không cắt góc**); phân tích cơ chế giảm số node mở rộng và đối chiếu thực nghiệm với A\* trên MovingAI (`room` & `maze`).  
> **Mã nguồn liên quan:** [jps.py](../src/pathfinding/algorithms/jps.py), [test_jps.py](../tests/test_jps.py), [jps_experiments.py](../scripts/jps_experiments.py).

---

## 1. Đặt vấn đề: Tính đối xứng đường đi trên lưới đồng nhất

### 1.1. Định nghĩa bài toán & mô hình di chuyển
Cho lưới 2D $G = (V, E)$ kích thước $W \times H$ với tập ô đi được $V_{\text{free}} \subseteq \{0,\dots,W-1\} \times \{0,\dots,H-1\}$, điểm xuất phát $s \in V_{\text{free}}$ và đích $g \in V_{\text{free}}$. Quy tắc di chuyển chuẩn của dự án ([movement.py](../src/pathfinding/movement.py), [grid.py](../src/pathfinding/grid.py)):

- **8 hướng:** 4 bước trực giao $(\pm 1, 0), (0, \pm 1)$ có chi phí $1$, và 4 bước chéo $(\pm 1, \pm 1)$ có chi phí $\sqrt{2}$.
- **Cấm cắt góc (No corner cutting):** bước chéo từ $(x, y)$ đến $(x + dx, y + dy)$ với $|dx|=|dy|=1$ chỉ hợp lệ khi **cả ba** ô $(x+dx, y+dy)$, $(x+dx, y)$ và $(x, y+dy)$ đều đi được.
- **Mục tiêu:** tìm đường đi hợp lệ $P = \langle p_0, p_1, \dots, p_k \rangle$ ($p_0 = s, p_k = g$) tối thiểu hóa tổng độ dài $\text{len}(P) = \sum_{i=0}^{k-1} c(p_i, p_{i+1})$.

Bài toán tìm đường ngắn nhất đơn đích trên đồ thị lưới có chi phí dương thuộc lớp **$\mathbf{P}$** (giải được trong $O(|E| \log |V|) = O(|V| \log |V|)$ với Dijkstra/A\*).

### 1.2. Hiện tượng bùng nổ đối xứng đường đi trong A\*
Trên lưới chi phí đồng nhất (uniform-cost grid), giữa hai ô không có vật cản chắn ở giữa tồn tại **rất nhiều đường đi ngắn nhất có cùng độ dài** (ví dụ từ $(0,0)$ đến $(4,2)$, bất kỳ hoán vị nào gồm 2 bước chéo và 2 bước ngang đều có độ dài $2\sqrt{2} + 2$).

A\* chuẩn không phân biệt các hoán vị tương đương này: khi mở rộng vùng không gian trống, A\* đẩy hàng loạt ô trung gian có cùng giá trị $f = g + h$ vào priority queue (`open`), đóng vào `closed`, và tính lại $g$ cho từng ô lân cận. Đây chính là nguyên nhân khiến A\* mở rộng hàng chục nghìn đến hàng trăm nghìn node ngay cả trong các phòng trống hoặc hành lang rộng.

**Ý tưởng cốt lõi của Jump Point Search (Harabor & Grastien, AAAI 2011 / JAIR 2014):** loại bỏ hoàn toàn tính đối xứng này ngay trong quá trình tìm kiếm trực tuyến bằng hai cơ chế:
1. **Neighbor Pruning (Cắt tỉa láng giềng):** dựa vào hướng đi tới node hiện tại, loại bỏ các láng giềng chắc chắn có đường đi thay thế ngắn hơn hoặc bằng mà không cần đi qua node hiện tại.
2. **Jumping (Nhảy qua các điểm trung gian):** bỏ qua việc đưa các node chỉ có láng giềng tự nhiên vào `open`/`closed`, chỉ dừng lại tại các **Jump Point** (nút rẽ bắt buộc do vật cản hoặc đích $g$).

---

## 2. Quy tắc Neighbor Pruning & Forced Neighbors (No Corner Cutting)

Giả sử ta đến ô $x$ từ ô cha $p = x - \vec{d}$ với vector hướng đơn vị $\vec{d} = (dx, dy) \in \{-1,0,1\}^2 \setminus \{(0,0)\}$. Xét một láng giềng hợp lệ $n \in \text{neighbors}(x) \setminus \{p\}$.

### 2.1. Định nghĩa hình thức Natural & Forced Neighbors
Ký hiệu $\text{len}(\langle u, \dots, v \rangle \setminus x)$ là độ dài đường đi ngắn nhất từ $u$ đến $v$ chỉ đi qua các láng giềng của $x$ mà **không đi qua $x$**.

- **$n$ bị cắt tỉa (pruned)** nếu:
  $$\text{len}(\langle p, \dots, n \rangle \setminus x) \le \text{len}(\langle p, x, n \rangle)$$
  (tức tồn tại đường đi từ $p$ tới $n$ tránh $x$ mà ngắn hơn hoặc bằng, và nếu bằng thì có thể ưu tiên theo quy ước chuẩn hóa thứ tự bước). Cụ thể hơn trong định nghĩa JPS:
  - Khi đi thẳng (cardinal): cắt tỉa nếu $\le$ (bằng nhau thì cắt tỉa mọi đường vòng qua $x$).
  - Khi đi chéo (diagonal): cắt tỉa nếu $<$ (chỉ giữ lại các hướng tự nhiên có chi phí tối ưu và ưu tiên bước chéo trước).
- **$n$ là Natural Neighbor (láng giềng tự nhiên):** tập láng giềng còn lại khi không có vật cản xung quanh $x$:
  - Nếu $\vec{d} = (dx, 0)$ (ngang) hoặc $(0, dy)$ (dọc): chỉ có **1** láng giềng tự nhiên là bước tiến thẳng $x + \vec{d}$.
  - Nếu $\vec{d} = (dx, dy)$ với $|dx|=|dy|=1$ (chéo): có **3** láng giềng tự nhiên là $(x+dx, y)$, $(x, y+dy)$, và $(x+dx, y+dy)$ (với bước chéo chỉ hợp lệ khi cả hai ô trực giao kề đều đi được).
- **$n$ là Forced Neighbor (láng giềng cưỡng bức):** $n$ **không** phải natural neighbor của $x$, nhưng:
  $$\text{len}(\langle p, x, n \rangle) < \text{len}(\langle p, \dots, n \rangle \setminus x).$$

### 2.2. Khác biệt quan trọng: Có cắt góc (AAAI 2011) vs Cấm cắt góc (JAIR 2014 / Dự án)
Trong bài báo gốc AAAI 2011 cho phép cắt góc, bước chéo có thể xuất hiện forced neighbor khi một trong hai ô $(x-dx, y)$ hoặc $(x, y-dy)$ bị chặn. Tuy nhiên, trong mô hình **cấm cắt góc** bắt buộc của đề tài ([README.md §3.2](../README.md)):

#### Mệnh đề 1 (Bước chéo không có Forced Neighbor khi cấm cắt góc)
*Nếu đường đi từ $p = (x-dx, y-dy)$ tới $x = (x,y)$ là bước chéo hợp lệ dưới quy tắc cấm cắt góc, thì $x$ có **0 forced neighbor**.*

**Chứng minh:**  
Vì $p \to x$ là bước chéo hợp lệ và không được cắt góc, cả hai ô $u_1 = (x - dx, y)$ và $u_2 = (x, y - dy)$ bắt buộc phải đi được (`walkable`). Xét mọi ô trong vùng $3 \times 3$ quanh $x$ không nằm trong tập $\{p, (x+dx, y), (x, y+dy), (x+dx, y+dy)\}$:
1. Với $u_1 = (x - dx, y)$: đường đi trực tiếp $p \to u_1$ dài $1 < \sqrt{2} + 1 = \text{len}(\langle p, x, u_1 \rangle)$.
2. Với $u_2 = (x, y - dy)$: đường đi trực tiếp $p \to u_2$ dài $1 < \sqrt{2} + 1 = \text{len}(\langle p, x, u_2 \rangle)$.
3. Với $v_1 = (x + dx, y - dy)$: nếu $v_1$ đi được, thì vì $u_2$ đi được, đường đi thẳng 2 bước $p \to u_2 \to v_1$ hợp lệ và có độ dài $1 + 1 = 2 < 2\sqrt{2} = \text{len}(\langle p, x, v_1 \rangle)$.
4. Với $v_2 = (x - dx, y + dy)$: tương tự, vì $u_1$ đi được, $p \to u_1 \to v_2$ có độ dài $2 < 2\sqrt{2} = \text{len}(\langle p, x, v_2 \rangle)$.

Không có láng giềng nào ngoài 3 natural neighbors đạt bất đẳng thức nghiêm ngặt $<$. Vậy tập forced neighbors của bước chéo là $\emptyset$. $\blacksquare$

#### Mệnh đề 2 (Forced Neighbors của bước thẳng khi cấm cắt góc)
Xét bước ngang $\vec{d} = (dx, 0)$ từ $p = (x - dx, y)$ đến $x = (x, y)$ (bước dọc $(0, dy)$ hoàn toàn đối xứng). Với mỗi phía $s \in \{-1, +1\}$:
- Nếu ô $(x - dx, y + s)$ **bị chặn** và ô $n_{\perp} = (x, y + s)$ **đi được**, thì:
  1. **$n_{\perp} = (x, y + s)$ là forced neighbor** vì $p \to (x-dx, y+s)$ bị chặn và $p \to n_{\perp}$ bị cấm cắt góc, nên mọi đường tránh $x$ từ $p$ tới $n_{\perp}$ đều phải đi vòng ít nhất $3$ bước (hoặc qua phía đối diện), lớn hơn hẳn $\text{len}(\langle p, x, n_{\perp} \rangle) = 2$.
  2. **Nếu $(x + dx, y)$ và $n_{\angle} = (x + dx, y + s)$ cùng đi được, thì $n_{\angle}$ cũng là forced neighbor** (forced diagonal), vì $\text{len}(\langle p, x, n_{\angle} \rangle) = 1 + \sqrt{2} \approx 2.414$, trong khi mọi đường từ $p$ tới $n_{\angle}$ không qua $x$ không thể cắt góc qua $(x-dx, y+s)$, nên có độ dài tối thiểu $3$ (ví dụ qua $(x, y-s)$ hoặc dài hơn) hoặc $2 + \sqrt{2}$ nếu vòng qua các ô khác.

**Phản ví dụ nếu bỏ sót forced diagonal $(x+dx, y+s)$:**  
Xét lưới $3 \times 3$ (đã kiểm chứng trong `test_forced_diagonal_needed_for_optimality` ở [test_jps.py](../tests/test_jps.py)):
```text
@ . G     s = (0, 1), G = (2, 0), vật cản @ = (0, 0)
S . .     p = (0, 1) -> x = (1, 1) (bước ngang dx=1, dy=0)
. . .
```
Tại $x = (1, 1)$: ô $(0, 0)$ bị chặn và $(1, 0)$ trống. Nếu chỉ thêm forced orthogonal $(1, 0)$ mà bỏ quên forced diagonal $G = (2, 0)$, JPS sẽ đi $(0,1) \to (1,1) \to (1,0) \to (2,0)$ với chi phí $3.0$, **sai tối ưu** so với đường thật sự tối ưu $(0,1) \to (1,1) \to (2,0)$ có chi phí $1 + \sqrt{2} \approx 2.4142$.

*(Lưu ý cài đặt thực tế trong [jps.py](../src/pathfinding/algorithms/jps.py): khi kiểm tra forced neighbor lúc nhảy thẳng theo $(dx, 0)$, chỉ cần kiểm tra tồn tại $s \in \{-1, 1\}$ sao cho $(x - dx, y + s)$ bị chặn và $(x, y + s)$ đi được — vì khi đó $n_\perp$ chắc chắn là forced neighbor làm $x$ trở thành jump point; đến khi $x$ được mở rộng trong `_pruned_successors`, cả $n_\perp$ lẫn $n_\angle$ (nếu $(x+dx, y)$ và $(x+dx, y+s)$ hợp lệ) đều được sinh ra đầy đủ.)*

---

## 3. Jump Points & Thuật toán JPS

### 3.1. Định nghĩa Jump Point
Một ô $j$ là **jump point** theo hướng $\vec{d}$ từ cha $x$ nếu thỏa **ít nhất một** trong ba điều kiện:
1. $j = g$ (đích).
2. $j$ có ít nhất một forced neighbor theo hướng đến $\vec{d}$ (với quy tắc cấm cắt góc, điều kiện này chỉ xảy ra khi $\vec{d}$ là hướng thẳng).
3. $\vec{d} = (dx, dy)$ là hướng chéo, và từ $j$ nếu đi tiếp theo một trong hai hướng thẳng thành phần $(dx, 0)$ hoặc $(0, dy)$ sẽ tìm thấy một ô thỏa (1) hoặc (2).

### 3.2. Mã giả vòng lặp tìm kiếm & nhảy lặp (Iterative Jump)
Trong [jps.py](../src/pathfinding/algorithms/jps.py), hàm `_jump` được cài đặt **lặp (iterative)** thay vì đệ quy để tránh tràn ngăn xếp Python (`RecursionError`, giới hạn mặc định 1000) trên bản đồ $512 \times 512$ và giảm chi phí gọi hàm:

```text
function JUMP_CARDINAL(x, y, dx, dy, goal):
    cx, cy <- x + dx, y + dy
    while IN_BOUNDS(cx, cy) and WALKABLE(cx, cy):
        if (cx, cy) == goal: return (cx, cy)
        if HAS_CARDINAL_FORCED_NEIGHBOR(cx, cy, dx, dy): return (cx, cy)
        cx, cy <- cx + dx, cy + dy
    return None

function JUMP_DIAGONAL(x, y, dx, dy, goal):
    cx, cy <- x, y
    loop:
        nx, ny <- cx + dx, cy + dy
        if not IN_BOUNDS(nx, ny): return None
        if BLOCKED(nx, ny) or BLOCKED(cx + dx, cy) or BLOCKED(cx, cy + dy):
            return None                           // Cấm cắt góc
        if (nx, ny) == goal: return (nx, ny)
        if JUMP_CARDINAL(nx, ny, dx, 0, goal) != None
           or JUMP_CARDINAL(nx, ny, 0, dy, goal) != None:
            return (nx, ny)
        cx, cy <- nx, ny
```

Vòng lặp chính `solve`:
- Dùng `open` (min-heap theo $(f, h, \text{counter}, g_{\text{push}}, \text{node})$ với lazy deletion) tương tự A\*.
- Mỗi lần pop $s$ không nằm trong `closed` (và chưa bị `g` tốt hơn ghi đè):
  - Nếu $s = g$: truy ngược chuỗi jump point từ `parent`, sau đó **mở rộng từng đoạn thẳng/chéo** (`_expand_jump_path`) thành dãy ô liền kề đơn vị để đảm bảo hợp lệ theo hợp đồng `validate_grid_path`.
  - Ngược lại: xác định hướng đến $(in\_dx, in\_dy) = (\text{sign}(s_x - p_x), \text{sign}(s_y - p_y))$ (bằng $(0, 0)$ tại $s_{\text{start}}$), lấy các hướng kế tiếp từ `_pruned_successors`, nhảy tới $j = \text{jump}(s, dir_x, dir_y, g)$, và cập nhật $g[j] = g[s] + \text{dist}(s, j)$.

---

## 4. Chứng minh điều kiện đảm bảo tính tối ưu

### 4.1. Bổ đề chuẩn hóa đường đi (Diagonal-First Canonical Ordering)
Xét mọi đường đi hợp lệ $P$ từ $s$ đến $g$ trên lưới 8 hướng không cắt góc. Nếu trên $P$ có hai bước thẳng liên tiếp vuông góc $(u \to u + \vec{d}_1 \to u + \vec{d}_1 + \vec{d}_2)$ tạo thành một góc vuông ở phía không bị cản (tức cả 4 ô xung quanh hình vuông $2 \times 2$ đều trống), ta luôn có thể thay bằng một bước chéo duy nhất $u \to u + \vec{d}_1 + \vec{d}_2$ làm giảm độ dài từ $2$ xuống $\sqrt{2}$.

Tương tự, nếu trên đoạn đường không bị cản có một bước thẳng đi trước một bước chéo $u \to u + \vec{d}_c \to u + \vec{d}_c + \vec{d}_{\text{diag}}$ mà ô $(u + \vec{d}_{\text{diag}})$ và các ô kề đều hợp lệ, ta có thể hoán đổi thứ tự thành **đi chéo trước, đi thẳng sau** với **cùng tổng độ dài**. Lặp lại phép hoán đổi này cho đến khi không còn cặp (thẳng trước, chéo sau) hợp lệ nào nữa, ta thu được **đường đi chuẩn tắc (canonical optimal path)** $P^*$.

### 4.2. Định lý bảo toàn tính tối ưu & đầy đủ của JPS
**Định lý:** *Nếu heuristic $h$ là admissible và consistent trên lưới 8 hướng đồng nhất không cắt góc, và phép cắt tỉa + nhảy điểm tuân thủ Mệnh đề 1–2, thì JPS là thuật toán **complete** (luôn tìm được đường nếu tồn tại) và **optimal** (chi phí trả về bằng đúng chi phí tối ưu của A\* / Dijkstra).*

**Phác thảo chứng minh:**
1. **Bảo toàn đường đi tối ưu trong đồ thị jump point $G_J$:** Xét một đường đi tối ưu chuẩn tắc $P^* = \langle p_0, p_1, \dots, p_k \rangle$ từ $s = p_0$ tới $g = p_k$. Mọi đỉnh rẽ hướng trên $P^*$ mà không thể hoán đổi được nữa buộc phải do có vật cản cản đường hoán đổi:
   - Nếu đổi từ hướng thẳng sang hướng khác: tại điểm rẽ $p_i$, việc không thể đi tắt trước đó chứng tỏ một ô phía sau bên hông tại $p_{i-1} + \vec{d}_{\perp}$ bị chặn — tức bước rẽ tiếp theo **đúng là một forced neighbor** theo Mệnh đề 2, do đó $p_i$ là một jump point.
   - Nếu chuyển từ hướng chéo sang hướng thẳng mà không phải do bước tiếp theo bị chặn ở hướng chéo: mọi đường chéo kết thúc hoặc tại đích $g$, hoặc tại một bước thẳng mà hướng thẳng đó về sau gặp jump point / đích — do đó điểm kết thúc đoạn chéo thỏa điều kiện (3) của jump point.
   - Như vậy, dãy điểm rẽ chuẩn tắc $\langle s = j_0, j_1, \dots, j_m = g \rangle$ trên $P^*$ là một đường đi có thực trong đồ thị ẩn các jump point $G_J$, với độ dài chính xác bằng $\text{len}(P^*)$.
2. **Admissibility & Consistency trên $G_J$:** Vì mọi cung $(j_r, j_{r+1})$ trong $G_J$ tương ứng với một đoạn thẳng/chéo hợp lệ trên lưới $G$ có chi phí $c_J(j_r, j_{r+1}) = \text{octile}(j_r, j_{r+1})$, và khoảng cách octile thỏa bất đẳng thức tam giác trên lưới, nên với mọi cung $(u, v) \in G_J$:
   $$h_{\text{octile}}(u) \le c_J(u, v) + h_{\text{octile}}(v), \quad h_{\text{octile}}(g) = 0.$$
   Do đó A\* chạy trên $G_J$ mở rộng mỗi jump point tối đa **1 lần** và chắc chắn trả về giá trị tối ưu khi pop $g$ ra khỏi `open`.
3. **Tính đầy đủ (Completeness):** Tập đỉnh jump point hữu hạn ($|V_J| \le |V_{\text{free}}|$), mọi bước nhảy đều có chi phí $\ge 1 > 0$, nên vòng lặp luôn dừng; nếu tồn tại đường đi trên $G$ thì tồn tại đường chuẩn tắc trên $G_J$ và JPS sẽ tìm ra. $\blacksquare$

### 4.3. Các điều kiện biên làm mất tính tối ưu nếu vi phạm
JPS **không còn tối ưu** nếu thiếu bất kỳ điều kiện nào sau đây:
1. **Không đồng nhất quy tắc cắt góc** giữa mô hình và hàm pruning/jump (ví dụ dùng forced neighbor của AAAI 2011 trên lưới cấm cắt góc sẽ gây đường đi không hợp lệ hoặc mất đường tối ưu).
2. **Bỏ sót forced diagonal** $(x + dx, y + s)$ trong `_pruned_successors` (như phản ví dụ Mục 2.2).
3. **Chi phí lưới không đồng nhất** (weighted grid, ví dụ đầm lầy chi phí $5$): tính đối xứng độ dài đường đi không còn đúng nên không thể nhảy mù qua các ô có chi phí khác nhau.
4. **Heuristic không admissible** (ví dụ dùng Manhattan thay cho Octile trên lưới 8 hướng).

---

## 5. Phân tích độ phức tạp & Cơ chế giảm số node mở rộng

### 5.1. Độ phức tạp thời gian và bộ nhớ
Gọi $|V_J| \le |V|$ là số jump point được sinh/mở rộng, và $C_{\text{scan}}$ là tổng số ô lưới được hàm `_jump` quét qua:
- **Bộ nhớ:** $O(|V_J|)$ cho `open`, `closed`, `g_score`, `parent` (giảm từ $O(|V|)$ xuống $O(|V_J|)$ vì các ô trung gian trên tia nhảy không bao giờ được lưu vào bảng băm hay heap).
- **Thời gian:**
  $$T_{\text{JPS}} = O(|V_J| \log |V_J| + C_{\text{scan}}).$$
  Trong trường hợp xấu nhất lý thuyết (bản đồ nhiều vật cản xen kẽ như bàn cờ khiến hầu hết ô là jump point), $|V_J| = \Theta(|V|)$ và $T_{\text{JPS}} = O(|E| \log |V|)$, tương đương A\*. Tuy nhiên trên các bản đồ có cấu trúc thực tế (phòng, hành lang rộng), $|V_J| \ll |V|$ giúp phần chi phí logarit trên heap $O(|V_J| \log |V_J|)$ giảm **1–3 bậc độ lớn**.

### 5.2. Cơ chế giảm node mở rộng và đánh đổi chi phí quét (`cells_scanned`)
Tại sao JPS nhanh hơn A\* dù tổng số ô đi qua `cells_scanned` có thể gần bằng (thậm chí nhỉnh hơn nhẹ) số node mở rộng của A\*?
1. **Giảm thao tác heap $O(\log |open|)$:** A\* phải thực hiện `heappush`/`heappop` và băm từ điển `(x, y)` cho *tất cả* ô nằm trong tập mở rộng. JPS chỉ đưa các jump point vào heap, biến phần lớn thao tác thành vòng lặp tuyến tính siêu nhẹ chỉ đọc mảng ô lưới.
2. **Giảm áp lực bộ nhớ & cache locality:** Trên bản đồ lớn, `g_score`, `parent`, `closed` của A\* phình tới hàng trăm nghìn phần tử; trong khi JPS giữ các cấu trúc này chỉ vài chục đến vài nghìn phần tử.

### 5.3. Trường hợp tốt nhất & Trường hợp xấu nhất (Worst Cases)
- **Tốt nhất:** Không gian mở rộng lớn hoặc hành lang rộng ít góc rẽ (`maze512-32-0`, `64room_000`), nơi một bước nhảy dài đi qua hàng chục tới hàng trăm ô chỉ tốn **1** node trên heap.
- **Xấu nhất:**
  1. **Mê cung hành lang rộng 1 (`maze512-1-0`):** Mọi khúc quanh đều tạo forced neighbor hoặc kết thúc tia nhảy, độ dài nhảy trung bình rất ngắn nên $|V_J|$ chỉ nhỏ hơn $|V|$ vài lần.
  2. **Bản đồ hoàn toàn mở hoặc có nhiều tia chéo dài dẫn vào ngõ cụt:** Một bước nhảy chéo ở khoảng cách $k$ phải gọi tới $2k$ lượt quét thẳng ngang/dọc; nếu đường chéo dài mà không có jump point, $C_{\text{scan}}$ tăng theo bình phương chiều dài đoạn trống (tuy nhiên trong thực nghiệm bên dưới, ngay cả khi $C_{\text{scan}}$ xấp xỉ `A*_expanded`, chi phí mỗi lần quét 1 ô vẫn rẻ hơn rất nhiều so với 1 lần mở rộng node trong A\*).

---

## 6. Kết quả thực nghiệm & So sánh với A\* trên MovingAI

### 6.1. Thiết lập môi trường & quy chuẩn đo
- **Script tái lập:** `PYTHONPATH=src python scripts/jps_experiments.py` ([jps_experiments.py](../scripts/jps_experiments.py)).
- **Dữ liệu:** Toàn bộ **70 scenarios** chuẩn MovingAI trên **7 bản đồ** $512 \times 512$ thuộc **2 họ bản đồ** (`room`: `8room_000`, `16room_000`, `32room_000`, `64room_000`; `maze`: `maze512-1-0`, `maze512-8-0`, `maze512-32-0`), 10 scenarios/bản đồ.
- **Phần cứng & Runtime (ghi trong `results/jps/env.json`):** Windows 11 (`AMD64`, Intel64 Family 6 Model 197 Stepping 2, 16 CPUs), Python `3.13.13` (thuần standard library).
- **Xác minh tính đúng & tối ưu:** Tất cả **70/70** lời giải của JPS (cả không cache và có cache) đều vượt qua hàm kiểm định độc lập `validate_result` (`valid = 1`) và khớp chính xác `optimal_distance` với **`max_abs_gap = 0.0`**. *(Ghi chú: trong lần chạy này trên nhánh `jps` tách từ `main`, A\* baseline sử dụng `_FallbackAStar` theo đúng đặc tả README §7.1 do `AStar.solve` chưa được merge từ nhánh `origin/tmson`.)*

### 6.2. Bảng so sánh theo từng bản đồ (Median trên 10 scenarios/bản đồ)

| Bản đồ | Họ | A\* `expanded` | JPS `expanded` | Giảm `expanded` | A\* `runtime` (ms) | JPS `runtime` (ms) | Tăng tốc | JPS `cells_scanned` | Độ dài `jump_points` | `max \|gap\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8room_000.map` | room | 61,812.0 | 6,384.0 | **9.57×** | 412.87 | 59.52 | **6.08×** | 128,380 | 191.0 | 0.0 |
| `16room_000.map` | room | 33,595.0 | 885.0 | **37.12×** | 176.37 | 16.58 | **11.23×** | 67,822 | 77.0 | 0.0 |
| `32room_000.map` | room | 46,525.5 | 301.5 | **158.75×** | 405.23 | 18.07 | **21.09×** | 89,206 | 48.5 | 0.0 |
| `64room_000.map` | room | 33,476.0 | 45.5 | **708.08×** | 238.75 | 11.01 | **20.19×** | 61,212 | 23.5 | 0.0 |
| `maze512-1-0.map` | maze | 19,160.0 | 5,310.0 | **3.60×** | 58.93 | 21.43 | **2.72×** | 19,270 | 377.0 | 0.0 |
| `maze512-8-0.map` | maze | 157,609.5 | 1,444.5 | **109.44×** | 892.94 | 41.79 | **22.07×** | 167,640 | 179.0 | 0.0 |
| `maze512-32-0.map` | maze | 130,960.0 | 83.5 | **1,440.60×** | 841.06 | 23.94 | **32.32×** | 142,890 | 39.5 | 0.0 |

### 6.3. Tổng hợp theo họ bản đồ (Median ± IQR) & Kiểm định Wilcoxon

| Họ bản đồ | $n$ | A\* `expanded` (med ± IQR) | JPS `expanded` (med ± IQR) | Giảm `expanded` (med) | A\* `ms` (med ± IQR) | JPS `ms` (med ± IQR) | Speedup (med) | Wilcoxon `p_exp` | Wilcoxon `p_rt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `room` | 40 | 36,722.0 ± 58,714.8 | 301.5 ± 1,990.0 | **92.11×** | 247.26 ± 481.84 | 18.60 ± 32.92 | **13.71×** | $3.71 \times 10^{-8}$ | $3.71 \times 10^{-8}$ |
| `maze` | 30 | 92,428.5 ± 139,806.0 | 1,010.0 ± 1,880.2 | **109.44×** | 429.65 ± 910.33 | 31.05 ± 34.54 | **20.99×** | $1.83 \times 10^{-6}$ | $1.83 \times 10^{-6}$ |
| **Toàn bộ** | **70** | **51,902.5 ± 86,682.5** | **514.5 ± 1,968.8** | **109.44×** | **299.97 ± 586.53** | **21.85 ± 35.43** | **16.12×** | **$3.64 \times 10^{-13}$** | **$3.64 \times 10^{-13}$** |

Các giá trị cực trị ghi nhận được:
- **Giảm `expanded` mạnh nhất:** `maze512-32-0.map` (scenario 6, $L^* = 1452.71$): A\* mở rộng **203,498** node, JPS chỉ mở rộng **126** node (**1,615.06×**).
- **Tăng tốc cao nhất:** `maze512-32-0.map` (scenario 9): từ **1,402.53 ms** xuống **36.49 ms** (**38.44×**).
- **Trường hợp khó nhất (ít lợi thế nhất):** `maze512-1-0.map` (scenario 0, $L^* = 374.0$): A\* mở rộng **2,021** node vs JPS **581** node (**3.48×**), runtime từ **5.90 ms** xuống **2.88 ms** (**2.05×**).

### 6.4. Phân tích theo độ dài đường đi tối ưu (Scaling)

| Nhóm độ dài $L^*$ | $n$ | A\* `expanded` (med) | JPS `expanded` (med) | Giảm `expanded` | A\* `ms` (med) | JPS `ms` (med) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ngắn (`< 200`) | 5 | 1,093.0 | 22.0 | **31.23×** | 6.76 | 0.63 | **6.01×** |
| Trung bình (`200–600`) | 25 | 25,901.0 | 179.0 | **149.95×** | 176.97 | 12.20 | **14.53×** |
| Dài (`>= 600`) | 40 | 101,451.0 | 1,684.5 | **108.99×** | 649.78 | 40.01 | **20.61×** |

Khi đường đi càng dài ($L^* \ge 600$), tốc độ tương đối của JPS tăng từ **6.01×** lên **20.61×** do vùng tìm kiếm 2D của A\* phình rộng khiến chi phí `heapq` và bảng băm tăng mạnh, trong khi số jump point của JPS tăng chậm hơn nhiều.

### 6.5. Ablation: Bật vs Tắt Jump Cache trực tuyến (`use_jump_cache`)

| Họ bản đồ | JPS không cache (ms) | JPS có cache (ms) | `cells_scanned` (không cache) | `cells_scanned` (có cache) | Wilcoxon `p_cache_rt` |
|---|---:|---:|---:|---:|---:|
| `room` | **18.60** | 20.09 | 78,058 | 70,390 | $7.37 \times 10^{-6}$ |
| `maze` | **31.05** | 33.13 | 99,206 | 98,752 | $8.78 \times 10^{-2}$ |
| **Toàn bộ** | **21.85** | 25.68 | 84,968 | 83,942 | **$4.19 \times 10^{-5}$** |

**Nhận xét ablation:** Đây là một kết quả thực nghiệm đáng chú ý: mặc dù bật `use_jump_cache=True` làm giảm nhẹ số ô phải quét (`84,968 -> 83,942`, và trên `room` giảm ~10% từ `78,058 -> 70,390`), **thời gian chạy thực tế trên Python lại chậm hơn có ý nghĩa thống kê** (`21.85 ms` vs `25.68 ms`, $p = 4.19 \times 10^{-5}$). Nguyên nhân là trong tìm kiếm đơn truy vấn (single-query), một cặp `(x, y, dx, dy)` hiếm khi được nhảy lại nhiều lần, nên chi phí cấp phát tuple khóa + tra cứu `dict` cho mỗi bước nhảy phụ lớn hơn chi phí quét tuyến tính trực tiếp trên chuỗi ký tự `cells[y][x]`. Do đó, cấu hình mặc định `use_jump_cache=False` là lựa chọn thiết kế tối ưu hơn cho cài đặt Python trực tuyến.

### 6.6. Kết luận so sánh theo họ bản đồ
1. **Tính tối ưu & Đúng đắn:** JPS bảo toàn **100% tính tối ưu** của A\* trên cả 70/70 scenarios (`gap = 0.0`) dưới ràng buộc cấm cắt góc.
2. **Hiệu quả phụ thuộc vào hình học bản đồ:**
   - Trên bản đồ **phòng rộng / hành lang rộng** (`64room_000`, `32room_000`, `maze512-32-0`, `maze512-8-0`), JPS giảm số node mở rộng từ **~109× đến ~1,440×** và chạy nhanh hơn **20× – 32×**.
   - Trên **mê cung hẹp 1 ô** (`maze512-1-0`) hoặc **phòng nhỏ dày đặc** (`8room_000`), mật độ điểm rẽ cao khiến hệ số giảm `expanded` giảm xuống còn **3.60× – 9.57×** và speedup còn **2.72× – 6.08×**.
3. **Chênh lệch giữa `ExpRatio` và `Speedup`:** Trên `maze512-32-0`, JPS giảm số node mở rộng tới **1,440×** nhưng tăng tốc runtime **32.32×** — cho thấy JPS đã chuyển nút thắt cổ chai từ các phép toán cấu trúc dữ liệu ($O(|V| \log |V|)$) sang việc quét lưới tuyến tính `cells_scanned` (gần bằng số node A\* mở rộng nhưng chi phí trên mỗi ô thấp hơn hàng chục lần).
