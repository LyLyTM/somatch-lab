# somatch-lab

Mô phỏng đồ chơi của **stationary online matching** — thuật toán matching
online mà phân phối matching đầu ra không phụ thuộc thứ tự đến của cạnh —
từ bài báo *Beyond Maximum Entropy in Stationary Online Matching*
(arXiv:2612.28287, nộp 17/12/2026).

> **English summary.** A pure-Python toy simulation of stationary online
> matching (arXiv:2612.28287): edges activate independently with
> probabilities summing to at most 1 per vertex, arrive in adversarial
> order, and a stationary scheme must realise one fixed distribution
> over matchings in every order while accepting each edge with
> probability at least alpha given it is active. Everything is exact:
> enumeration over all matchings of small graphs, Newton fitting of
> product-law (maximum-entropy) weights to proportional marginals, and
> a self-contained simplex LP that computes the best stationary alpha
> of any small instance from the paper's insertion inequalities.
> Findings: on the extremal rare-diagonal four-cycle the proportional
> product law and the best single product law of any weights both
> converge to (sqrt(3)-1)/2 = 0.36603 as eps -> 0, exactly the paper's
> maximum-entropy mark, while mixing just two targeted laws
> (diagonals-only and side-maximal, weights 0.3/0.7) reaches the LP
> optimum 0.4000 on that instance — so the four-cycle is extremal for
> one law but not for stationary algorithms, and the paper's 0.3718
> two-law guarantee / 0.3742 upper bound are worst-case-over-graphs
> statements that this instance does not saturate. Random activation
> vectors never come near the marks (worst proportional alpha over
> 100 random instances per graph stays >= 0.41); the obstruction needs
> structured rare edges competing for common neighbours. The joint
> vacancy bound c(d) is tight only on the extremal four-cycle/triangle
> (random laws keep slack >= 0.027), the availability correlation
> flips sign exactly as the paper describes (positive on bipartite,
> negative on the rare-diagonal four-cycle), greedy online collapses
> to a 0.065 diagonal rate when diagonals arrive last, and mixing 64
> *random* feasible laws still reaches only 0.316 of the 0.402 LP
> optimum — the second law has to be targeted, not sampled.

## Bài báo nói gì

Mỗi cạnh active độc lập với xác suất `x_e` đã biết, tổng `x_e` tại mỗi
đỉnh ≤ 1. Cạnh đến theo thứ tự đối kháng; thuật toán chấp nhận/từ chối
ngay khi cạnh đến, các cạnh được chấp nhận phải tạo thành matching.
Bảo đảm `alpha` nghĩa là mọi cạnh được chấp nhận với xác suất ≥ `alpha`
khi nó active, tức `p_e / x_e ≥ alpha`. Thuật toán **stationary** phải
cho cùng một phân phối `mu` trên các matching ở mọi thứ tự đến — một
phân phối duy nhất phải chừa chỗ cho mọi cạnh có thể đến cuối cùng.

Kết quả chính của bài báo (số tác giả công bố): thuật toán stationary
đầu tiên cho đồ thị tổng quát đạt `alpha ≥ 0,3718`; trên đồ thị hai phía,
maximum entropy với marginal tỉ lệ `p_e = alpha x_e` là tối ưu ở
`(3-√5)/2 ≈ 0,38197`; phỏng đoán của Aminian–Niazadeh–Nuti rằng phương
pháp đó bảo đảm `(√3-1)/2 ≈ 0,36603` trên đồ thị tổng quát được chứng
minh, và ví dụ bốn chu trình với đường chéo hiếm khi active cho thấy
không một **product law** đơn lẻ nào (phân phối `mu(M) ∝ ∏ w_e`, cực đại
entropy cho marginal của nó) làm tốt hơn được dù chỉnh trọng số tùy ý.
Thuật toán thắng bound đó bằng cách trộn ngẫu nhiên **hai** product law
trước khi cạnh đầu tiên đến. Không thuật toán stationary nào bảo đảm
được `0,374181670` trên đồ thị đơn (Theorem 5.1). Chìa khóa là cận dưới
sắc cho xác suất hai đỉnh cùng trống (**joint vacancy** `q_uv`,
Theorem 3.1): nếu mỗi đỉnh bị phủ với xác suất ≤ `d` thì
`q_uv ≥ c(d)`, với `c(d) = √(d²+(1-d)²)-d` khi `d ≤ 4/7` (cực trị là
bốn chu trình), `1-3d/2` khi `4/7 < d < 2/3` (cực trị là tam giác).

Hai công thức nền được cài nguyên văn: `mu` stationary khả thi khi và
chỉ khi **bất đẳng thức chèn** `(1-x_e) mu(S+e) ≤ x_e mu(S)` với mọi
matching `S` và cạnh `e` có hai đầu trống trong `S` (Eq. 1); với product
law, `p_e = w_e q_uv` (Eq. 2) và khả thi khi `(1-x_e) w_e ≤ x_e`.

## Mô hình đồ chơi

Đồ thị nhỏ (tối đa 10 đỉnh/15 cạnh), liệt kê **toàn bộ** matching làm
oracle chính xác. Trọng số product law khớp marginal đích bằng Newton
trên `log w` (Jacobian là hiệp phương sai chỉ thị cạnh). Oracle LP tự
cài simplex hai pha: cực đại `alpha` trên mọi phân phối `mu` thỏa bất
đẳng thức chèn và `p_e ≥ alpha x_e` — tức bảo đảm stationary tốt nhất
của chính instance đó. Monte Carlo chỉ dùng để mô phỏng quy tắc cài đặt
online của bài báo (matching thăm dò + xác suất chấp nhận
`mu(S+e)/(x_e(mu(S)+mu(S+e)))`).

Chạy: `python3 -m unittest discover -s tests` (22 test) và
`python3 benchmarks/bench_somatch.py` (15 bảng, ~22 giây).

## Phát hiện

1. **Bốn chu trình đường chéo hiếm tái lập đúng mốc 0,36603.** Cạnh bên
   `x=(1-eps)/2`, đường chéo `x=eps`. Khi `eps` giảm 0,2 → 0,0001,
   alpha của product law tỉ lệ đi 0,4242 → 0,36605, bản mạnh `w_e ≤ x_e`
   của bài báo 0,3860 → 0,36604, và product law đơn tốt nhất với trọng
   số tùy ý (quét lưới trọng số cạnh bên) cũng về cùng giới hạn
   (0,36609 ở `eps=0,001` trong test) — đúng Theorem 3.2: một luật đơn
   bị khóa ở `(√3-1)/2` dù chỉnh trọng số thế nào.
2. **Nhưng trộn hai luật có chủ đích chạm đúng tối ưu LP của instance:
   0,4000.** Luật A chỉ chứa đường chéo (trọng số cạnh bên 0), luật B
   trọng số cạnh bên tối đa khả thi; trộn tối ưu (trọng số 0,30 cho
   luật A khi `eps→0`) cho min-rate bằng LP optimum ở mọi `eps` đã thử
   (0,4386/0,4175/0,4084/0,4016/0,4002/0,4000), giới hạn đúng 0,4.
   Vậy bốn chu trình là cực trị cho **một** product law chứ không cho
   thuật toán stationary: bảo đảm 0,3718 và trần 0,3742 của bài báo là
   phát biểu worst-case trên mọi đồ thị, instance cực trị của
   maximum-entropy không bão hòa chúng.
3. **Các hằng số đều là điểm cố định.** Union bound `1-2a=a` cho 1/3;
   cận joint vacancy `c(a)=a` cho 0,36603; tương quan dương hai phía
   `(1-a)²=a` cho 0,38197. Toàn bộ tiến bộ của bài báo nằm ở việc thay
   union bound bằng `c(d)` sắc.
4. **Instance đối xứng thì product law tỉ lệ đã tối ưu LP.** `x` đều
   `1/maxdeg`: tam giác 0,5000, C5 0,5455, C6 0,5556, K3,3 0,4884,
   K4 0,4737 — prop = LP tới 6 chữ số, trừ path6 (0,5528 vs 0,5556).
   Khoảng cách tới các mốc 0,366–0,382 chỉ xuất hiện khi `x` có cấu
   trúc đối kháng.
5. **`x` ngẫu nhiên không bao giờ gần mốc.** 100 instance ngẫu nhiên
   (tổng đỉnh ≤ 1) cho mỗi đồ thị: worst prop vẫn ≥ 0,41 (K4 0,4099,
   C4+chéo 0,4166, K3,3 0,4436, path6 0,4853), worst LP ≥ 0,43. Gap
   LP−prop trung bình 0,006–0,018, tối đa 0,060. Vật cản cần cạnh hiếm
   tranh chấp đỉnh kề chung, không phải nhiễu ngẫu nhiên.
6. **Cận `c(d)` chỉ chặt trên đồ thị cực trị.** 200 product law trọng
   số ngẫu nhiên trên C5/K4/K2,3/C6: slack `q-c(d)` nhỏ nhất 0,027–0,033.
   Đường cong cực trị bốn chu trình/tam giác chạm `c(d)` đúng bằng
   (kiểm chứng số học), hai nhánh gặp nhau tại `d=4/7, q=1/7`.
7. **Dấu tương quan lật đúng như bài báo mô tả.** Dưới luật tỉ lệ:
   C6 hai phía `q-(1-d)²=+0,080`, K3,3 `+0,064` (hai đầu trống cùng
   nhau nhiều hơn độc lập), bốn chu trình đường chéo hiếm `−0,034`
   (tranh chấp hai đỉnh kề chung), tam giác đúng 0.
8. **Greedy online sụp theo thứ tự, stationary thì không.** Bốn chu
   trình `eps=0,01`, tính chính xác mọi mẫu activation: đường chéo đến
   cuối thì rate đường chéo 0,065 (min 0,065), đến đầu thì min 0,371,
   trộn thì 0,258; stationary prop giữ 0,369 và LP 0,402 ở mọi thứ tự.
   Mô phỏng quy tắc cài đặt của bài báo khớp `mu` với TV ≈ 0,003 ở cả
   hai thứ tự cực đoan (60.000 lượt).
9. **Bất đẳng thức chèn phân biệt sắc.** Luật tỉ lệ khả thi: tỉ số vi
   phạm tối đa 0,887 ≤ 1. Trọng số cạnh bên phóng đại `w=5`: 5,53.
   Phân phối đều trên các maximal matching: vô hạn (có `S` xác suất 0
   mà `S+e` xác suất dương) — không stationary khả thi dù trông "công
   bằng".
10. **Trộn luật ngẫu nhiên vô dụng; luật thứ hai phải có chủ đích.**
    Từ điển `k` product law khả thi trọng số ngẫu nhiên, trộn tối ưu
    bằng LP: trên C4 `eps=0,01`, k=64 vẫn chỉ 0,316 so với LP 0,402
    (k=1: 0,145); K4/path6 `x` ngẫu nhiên tương tự (0,424/0,492 và
    0,490/0,541 ở k=64). Hai luật đúng chỗ (phát hiện 2) thắng 64 luật
    ngẫu nhiên — đúng tinh thần xây dựng của bài báo: luật thứ hai phải
    phủ đúng các cạnh luật đầu thiếu.
11. **Độ lỏng tổng đỉnh mua alpha rất đắt khi gần bão hòa.** Co `x`
    theo `s` trên C4 `eps=0,01`: prop 0,525/0,447/0,404/0,369 tại
    `s=0,5/0,7/0,85/1,0`; LP 0,536/0,466/0,429/0,402. Trên C6 đều,
    prop = LP ở mọi `s`.
12. **Entropy và bundle khớp lý thuyết.** Product law khớp marginal của
    `mu` LP-optimum có entropy cao hơn (C4: 1,843 vs 1,791; path6:
    2,154 vs 1,980) — LP optimum không phải maximum entropy. Gộp cạnh
    song song theo tổng trọng số/tổng activation giữ nguyên xác suất
    phủ đỉnh tới 6 chữ số.

## Giới hạn

Đồ chơi liệt kê toàn bộ matching nên chỉ đồ thị nhỏ; LP oracle tự cài
simplex bảng, chậm khi số matching lớn (Petersen 332 matching không
chạy LP trong benchmark). Quét "product law đơn tốt nhất" trên C4 dùng
đối xứng + lưới trọng số, không phải tối ưu toàn cục chứng minh được.
Tìm kiếm `x` ngẫu nhiên là bằng chứng thực nghiệm, không phải chứng
minh worst-case; xây dựng đồ thị trần 0,3742 của bài báo (chuỗi sao +
cạnh hiếm giữa lá) chưa được tái lập ở đây. Số 0,3718/0,3742 là số tác
giả công bố, lab này kiểm chứng cơ chế và các mốc suy ra được trên
instance nhỏ.

## Cấu trúc

- `somatch_lab/core.py` — liệt kê matching, product law, khớp trọng số
  Newton, alpha tỉ lệ (bisection), simplex LP oracle, trộn luật, cận
  `c(d)`, greedy chính xác, mô phỏng stationary, gộp bundle.
- `tests/test_core.py` — 22 test unittest.
- `benchmarks/bench_somatch.py` — 15 bảng số liệu ở trên.

## Nguồn

- Ru, Cao, Zhang, Zhao. *Beyond Maximum Entropy in Stationary Online
  Matching.* arXiv:2612.28287 (17/12/2026).
  https://arxiv.org/abs/2612.28287
