# spsgd-lab

Mô phỏng đồ chơi của **SP-SGD: A Stochastic Gradient Method with
Self-Piloted Sample Sizes** ([arXiv:2612.28818](https://arxiv.org/abs/2612.28818),
nộp 17/12/2026). Thay vì giảm step size, SP-SGD giữ step hằng
`η = (1−γ)/L` và giảm phương sai của ước lượng gradient: tolerance của
lần gọi oracle tiếp theo được cố định **trước khi rút mẫu**, chỉ từ ước
lượng trước đó,

```
τ_{k+1} = γ/(1+γ) · (‖G_k‖² + τ_k),     B_k = ⌈σ̂²/τ_k⌉
```

nên mọi ước lượng đều unbiased có điều kiện theo quá khứ. Đối chứng là
adaptive batching kiểu in-step (phóng to mẫu ngay tại điểm hiện tại tới
khi một test trên chính mẫu đó đạt) — Proposition 1 của bài báo chứng
minh cách này không thể bảo đảm cận phương sai tương đối
`E‖G−μ‖² ≤ γ‖μ‖²` và bias của nó là `−Cov(N, G_N)/E[N]`. Tác giả báo
SP-SGD dẫn đầu các baseline adaptive-batch và Adam trên bài Cauchy
M-estimation, thua nhẹ SGD chỉnh tay khi phương sai mỗi mẫu lớn (dữ liệu
thật a9a); số liệu đó là của tác giả, repo này kiểm chứng cơ chế bằng
mô hình tổng hợp có ground truth chính xác.

## Mô hình

- **Quadratic đường chéo** `f(x) = ½Σλᵢxᵢ²`, `λ` log-spaced trong
  `[μ, L]`, `L = 1`, `κ = L/μ`, `d = 20`, suboptimality khởi đầu 1,
  gradient/suboptimality chính xác. Oracle `G = ∇f + nhiễu Gaussian`
  tổng phương sai `σ²/B` (phân phối đúng của trung bình mini-batch dưới
  nhiễu Gaussian; `B` được đếm chứ không rút từng mẫu), `σ² = 1`.
- **Ước lượng trung bình scalar** rút từng mẫu thật, cho bias/sàn
  phương sai của test in-step (norm test nhân đôi mẫu, `σ` biết trước
  hoặc phương sai thực nghiệm `s²`).
- **Finite-sum** logistic có ridge và hồi quy interpolation không nhiễu
  (`n = 120, d = 8`): gradient từng mẫu chính xác, hiệp phương sai
  chính xác qua Cholesky, nên `σ²(x)` thật biết tại mọi điểm —
  interpolation có `σ²(x*) = 0`, logistic giữ `σ²(x*) ≈ 1,47`.
- Đối chứng: oracle test tương đối chính xác (dùng gradient thật —
  thứ Proposition 1 nói không cài được), in-step norm test, lịch batch
  tăng hình học định sẵn, SGD step giảm dần chỉnh bằng `μ` thật (lợi
  thế oracle SP-SGD không dùng), SGD step cố định.

## Phát hiện chính (benchmark 16 bảng, ~73 giây)

- **Bias in-step là thật, lớn, và khớp đẳng thức Proposition 1.**
  Norm test `γ = 0,1`: bias `+0,013/+0,028/+0,107/+0,155` tại
  `μ = 0,05/0,1/0,5/1,0` (luôn đẩy ra xa 0 — dừng sớm khi dao động
  thuận lợi), khớp `−Cov(N,G_N)/E[N]` tới 3 chữ số. Phương sai tương
  đối giao thật là `3,82/1,24/0,29/0,14` so với `γ = 0,1` hứa — vi
  phạm 38× ở `μ = 0,05`. Tại `μ = 0` sd kẹt ở `0,083` và 98,4% lượt
  chạy chạm trần 65.536 mẫu (sàn phương sai); `N` cố định cùng `E[N]`
  cho sd `0,0039` và bias ~0. Dùng phương sai thực nghiệm `s²` còn tệ
  hơn: relvar `26,9` tại `μ = 0,05`.
- **τ ở trạng thái cố định khớp Proposition 19.** `E[τ]` hội tụ về
  `γ‖∇f‖²/(1−γ)` từ cả hai phía mọi `γ` thử, và về 0 tại điểm dừng
  (không có sàn như in-step). Nhưng hằng số rất nhạy `γ`: `γ = 0,9`
  cho `τ* = 9‖∇f‖²`, `γ = 0,1` cho `τ* = ‖∇f‖²/9`.
- **Đánh đổi γ là đánh đổi mẫu↔update cực đoan** (`κ = 50`, đích
  subopt `10⁻³`): `γ = 0,05` cần 61 update nhưng 4,90 triệu mẫu;
  `γ = 0,9` cần 590 update và 319 nghìn mẫu (điểm tối ưu mẫu quanh
  `γ ≈ 0,9`, `γ = 0,95` đã quay đầu). Update ít hơn SGD giảm dần
  ~63× (120 so 7.555 tại `γ = 0,5`) nhưng mẫu nhiều hơn ~65×.
- **Chi phí mẫu bùng nổ theo độ điều kiện, không chỉ theo `κ` tuyến
  tính.** Mẫu tới đích (`γ = 0,5`): `κ = 1/5/20/50/200` →
  `931/2.475/80.971/494.203/5.277.914`, trong khi SGD giảm dần chỉ
  `397/1.188/4.692/7.555/26.346` và lịch batch định sẵn khớp tốc độ
  `5461/1567/3958/8636/20628`. Cơ chế: tolerance vô hướng theo `‖∇f‖²`
  đòi độ chính xác tương đối cả ở hướng cong yếu, nơi nhiễu gần như
  vô hại cho suboptimality — đúng điểm yếu quadratic ill-conditioned
  bài báo thừa nhận ở Appendix D.4. Ở `κ ≤ 5` SP-SGD ngang cơ; từ
  `κ = 20` thua mẫu 17–200×. Oracle test chính xác còn tốn mẫu hơn
  SP-SGD (1,06 triệu so 494 nghìn) — tự lái từ quá khứ rẻ hơn test
  lý tưởng vì `τ` bám gradient *cũ, lớn hơn*.
- **Ước lượng thấp σ² là có lợi — cho tới ngưỡng sụp đổ đúng
  `αγ = 1`.** `α = σ²/σ̂² = 1,5` cắt mẫu 494k → 156k; `α = 1,9` còn
  12,4k mẫu (40× ít hơn, update 120 → 198) và vẫn tới đích mọi seed.
  `α = 2,5` (`αγ = 1,25 > 1`): τ không co nữa, kẹt subopt `0,079`
  sau 5.000 update — ngưỡng Remark 2 là vách đá thật, và phía an
  toàn của nó là nơi rẻ nhất. Ngược lại ước lượng cao σ² (`α = 0,25`)
  tốn 3,57 triệu mẫu. `τ₀` lệch 8 bậc độ lớn chỉ đổi tổng mẫu ±14% —
  tự lái tự sửa khởi tạo rất nhanh.
- **Cap batch thực tế thắng không cap ở ngân sách cố định.** Ngân
  sách 300k mẫu: cap `B ≤ 1000` đạt subopt `1,6×10⁻⁴`, cap 100 đạt
  `1,35×10⁻³`, không cap chỉ `1,5×10⁻³` (ngân sách bị vài batch cuối
  khổng lồ ăn hết), cap 10 kẹt `0,013` và τ đứng ở `0,048` — quy tắc
  dừng theo τ sẽ không bao giờ kích hoạt dưới cap chặt.
- **Quy tắc dừng `T(ε)` rẻ và bảo thủ; `T̄(ε)` đắt thảm họa trong đồ
  chơi này.** `T(10⁻³)`: 44 update, 12.117 mẫu, `‖∇f‖²` thật
  `9,2×10⁻⁴`. `T̄(ε)` với mọi `ε ∈ {10⁻², 10⁻³, 10⁻⁴}` đều chưa dừng
  sau 29,5 triệu mẫu (ngưỡng `ε/k²` chạy nhanh hơn τ co được, batch
  phình không chặn) — đắt hơn `T` ít nhất 66.000× ở `ε = 10⁻²`, xa
  hơn khoảng 170–4.400× bài báo đo trên quadratic của họ.
- **Step phân tích không tối ưu trong đồ chơi, momentum thì cứu
  mẫu.** Nhân step `×3` (η = 1,5/L) cắt mẫu 494k → 67k, `×3,9` còn
  35k nhưng update quay đầu tăng (208) gần biên ổn định `2/L`.
  Momentum 0,8 (mở rộng Appendix D) cắt mẫu còn 17,3k (29×) và update
  120 → 66 — gần như xóa khoảng cách mẫu với lịch batch định sẵn,
  vì nó chữa đúng bệnh ill-conditioning mà tolerance vô hướng gây ra.
- **Đuôi nặng gần như không cắn.** Nhiễu t với df = 3 (cùng phương
  sai): mẫu trung vị 591k so 494k Gaussian, worst-case không tệ hơn
  (746k so 789k) — chỉ cần mô-men bậc hai đúng như lý thuyết.
- **Lịch batch định sẵn bền với lệch tốc độ hơn kỳ vọng.** Nhân mũ
  tốc độ tăng batch `0,5×–2×` so tốc độ khớp: mẫu 7,3k–15,5k, mọi
  cấu hình tới đích — trong đồ chơi này "lịch phải khớp hằng số co
  chưa biết" không phải vấn đề thực tế, vì đích subopt tha thứ
  phương sai tương đối rất lớn. SP-SGD thắng ở chỗ khác: không cần
  biết trước cả `κ` lẫn ngân sách, có quy tắc dừng, và update ít.
- **Finite-sum: σ²(x) quyết định tất cả.** Logistic (σ²(x*) ≈ 1,47):
  SP-SGD `γ = 0,5` đạt subopt `1,0×10⁻⁴` sau 22 update/48k mẫu, SGD
  sqrt batch 8 chỉ `1,05×10⁻²` cùng ngân sách 60k — ở đây SP-SGD
  thắng rõ. Interpolation (σ²(x*) = 0): σ̂² cố định tại x₀ lãng phí
  43k mẫu cho subopt `3,4×10⁻⁴`; ước lượng lại σ² từ iterate trước
  (ý Appendix D.5) chỉ tốn **685 mẫu** và về subopt ~10⁻¹⁸ — 63× ít
  mẫu hơn, vì batch tự co khi phương sai thật tắt dần. Trên logistic
  bản adaptive không giúp (σ² thật gần hằng).
- **Song song hóa đảo ngược kết luận.** Mô hình thời gian
  `Σ⌈B/W⌉`: ở độ rộng song song `W = 4096`, SP-SGD xong trong 196
  đơn vị thời gian so lịch batch 251 và SGD giảm dần 9.516 (batch 1
  không song song được). SP-SGD là thuật toán đổi mẫu lấy độ trễ —
  chỉ đáng giá khi mẫu song song rẻ.

## Chạy

```bash
python3 -m unittest discover -s tests   # 25 test
python3 benchmarks/bench_spsgd.py       # 16 bảng, ~73 giây
```

Python thuần, không phụ thuộc ngoài.

## English summary

Toy simulation of SP-SGD (arXiv:2612.28818): constant step
`(1−γ)/L`, tolerance `τ_{k+1} = γ/(1+γ)(‖G_k‖² + τ_k)` fixed before
sampling, batch `⌈σ̂²/τ_k⌉`. Findings: in-step norm-test bias is large
(+0.107 at μ=0.5, γ=0.1), matches the Proposition 1 identity, and its
delivered relative variance violates the promised γ by up to 38× near
stationarity, with a variance floor at μ=0; the fixed-state tolerance
matches Proposition 19 exactly. On ill-conditioned quadratics SP-SGD
uses ~63× fewer updates but ~65× more samples than μ-tuned diminishing
SGD (κ=50), because a scalar tolerance demands relative accuracy even
in flat directions where noise is harmless. Underestimating σ² helps
dramatically until the αγ=1 cliff (α=1.9: 40× fewer samples; α=2.5:
stalls). A practical batch cap beats uncapped SP-SGD at fixed budget;
the T̄(ε) stopping rule is catastrophically expensive here; momentum
0.8 cuts samples 29×; heavy tails barely matter; adaptive σ²
re-estimation wins 63× on interpolation problems where σ²(x)→0; and
under a parallel wall-clock model SP-SGD wins once batch width is
large. Pure Python, 25 tests, 16 benchmark tables.
