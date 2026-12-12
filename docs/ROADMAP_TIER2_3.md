# Lộ trình Nâng cấp Kiến trúc Tier 2 & Tier 3 (`osu-vision-agent`)

Tài liệu này lưu lại kế hoạch chi tiết cho **Tier 2** và **Tier 3**, tiếp nối sau khi hoàn thành **Tier 1 (`FrameNetV5` — RepVGG + CoordConv + Temporal Diff + Global Self-Attention + FPN Stride-4 Sub-pixel SoftArgmax + Attention-Pooled Click Head + Multi-GPU DDP)**.

---

## Tổng quan mục tiêu qua các tầng

| Phiên bản / Tầng | Trọng tâm nâng cấp | Dataset yêu cầu | Mục tiêu kỹ thuật & KPI |
| :--- | :--- | :--- | :--- |
| **Baseline (`joint_v4`)** | VGG 7-layer + `SoftArgmax` `15×20` + `AvgPool(3,4)` click head | `160×120` gray, `stack=4` (`0,1,2,3`), 1 skin | `val_mean_px = 11.23`, `val_median_px = 6.52`, `press_prec = 91.2%–93.0%`, `1761111[X]` `97.59%` acc (`6` Miss) |
| **Tier 1 (`joint_v5`)** | `FrameNetV5` (`RepVGG` + `CoordConv` + `Temporal Diff` + `GlobalContext2D` + FPN `30×40` sub-pixel + Attention-Pooled Click Head) + `offsets=0,1,2,4,8,16` + 2×T4 DDP | Dùng lại dataset `v4` (`160×120` gray, zero re-export) | Giảm mạnh `val_mean_px` / `val_median_px`, cải thiện `press_precision_tol1`, giữ ONNX `< 4.5 ms` CUDA / `< 9.5 ms` CPU |
| **Tier 2 (Multimodal & Memory)** | **Audio-Visual Fusion** + **RGB `240×180` / Multi-skin** + **Stateful `ConvGRU` Streaming Memory** | Export thế hệ mới (RGB + Audio PCM/Mel + Multi-skin) | Chơi tốt **OD10**, **Hidden (HD)**, **CS nhỏ (CS6–CS7)**, map **8★–10★**, UR thấp, không phụ thuộc 1 skin |
| **Tier 3 (Beyond BC)** | **Closed-loop DAgger** + **Offline-to-Online RL (PPO / AWR)** trên `OsuAuto.Host` | Replay rollout trực tiếp từ `OsuAuto.Host` | Giảm miss thực chiến 3x–5x, tự phục hồi sau lệch nhịp/notelock dưới độ trễ pipeline 20–30 ms |

---

## Tier 2 — Multimodal Input & Streaming Memory

### 2.1 Audio-Visual Fusion (Phá trần Rhythm Timing & Mod Hidden)
- **Động lực:** Game nhịp điệu nhưng `joint_v4` / `joint_v5` chỉ nhìn pixel và bị "điếc", phải tự đoán thời điểm hit từ độ co approach circle (vốn chỉ thay đổi ~1 px trong vài chục ms và biến mất hoàn toàn khi bật mod **Hidden (HD)**).
- **Thiết kế đề xuất:**
  - Thu âm thanh game (WASAPI loopback trong Rust runner + audio render trong `OsuAuto.Host`), lấy cửa sổ trượt **200–300 ms** gần nhất (log-mel spectrogram 32–40 bins hoặc onset flux + RMS envelope ở 100 Hz).
  - Nhánh **Audio Encoder 1D-CNN / TCN** siêu nhẹ (~0.1M params, latency `< 0.2 ms`) trích xuất vector `f_audio` (`128` chiều).
  - **Cross-modal Fusion:** Đưa `f_audio` qua FiLM / concatenation vào **Click Head** (`press_logit`, `down_logit`) và thêm auxiliary loss dự đoán *time-to-next-beat / onset* để ép model khóa pha nhịp.
- **Kỳ vọng:** Khóa timing `300` (OD9–OD10) chặt hơn rõ rệt, đủ khả năng học mod **HD** khi bổ sung HD exports vào tập train.

### 2.2 Độ phân giải RGB cao hơn (`240×180` hoặc `320×240`) + Multi-skin Randomization
- **Động lực:** Ở `160×120` grayscale, các nốt CS6–CS7 chỉ còn vài pixel, mất hoàn toàn combo color để phân biệt các nốt đè nhau trong stream/stack, và model hiện đang khóa cứng vào 1 skin `[NM] Project Minimalist`.
- **Thiết kế đề xuất:**
  - Tăng capture resolution lên `240×180` hoặc `320×240` RGB (`3` kênh thay vì `1` kênh). Giảm độ dài temporal stack trực tiếp nếu kết hợp với `ConvGRU` ở mục 2.3 để tổng compute/frame vẫn giữ trong ngân sách `100 Hz`.
  - Render dataset với `5–10` skin phổ biến (Minimalist, WhiteCat, Rafis, Aristia, YUGEN, Argon...) + augmentation độ sáng/tương phản/gamma/kích thước con trỏ/màu sắc nhẹ (Domain Randomization).
  - Mở rộng `play/runner-rs/src/processor.rs` (D3D11 compute shader) hỗ trợ xuất RGBA/RGB resize bên cạnh mode gray cũ.

### 2.3 Stateful Recurrent Streaming (`ConvGRU` / `GRU` ẩn theo từng tick 100 Hz)
- **Động lực:** Multi-frame stack tĩnh (`offsets=[0,1,2,4,8,16]`) mới nhìn được **160 ms**, trong khi approach circle AR8–AR9 kéo dài **450–750 ms** và các đoạn stream/slider dài cần ngữ cảnh liên tục. Ngoài ra stack `6` frame mỗi tick làm stem Conv tốn gấp 2–3x tính toán không cần thiết.
- **Thiết kế đề xuất:**
  - Mỗi tick chỉ feed **1 frame mới nhất** (+ audio window mới nhất), cập nhật trực tiếp trạng thái ẩn không gian `h_t` tại `stride 16` (`8×10` hoặc `12×15`) qua 1 tầng **ConvGRU nhẹ** + vector `h_click` ở Click Head.
  - **Hợp đồng ONNX & Rust (`play/runner-rs/src/model.rs`):**
    - Inputs: `frame (1, C, H, W)`, `aux (1, 2)`, `audio (1, A, T)` (nếu bật Audio), `h_in (1, C_h, H_h, W_h)`.
    - Outputs: `out (1, 4)`, `attention (1, gh, gw)`, `h_out (1, C_h, H_h, W_h)`.
    - Rust runner giữ buffer `h_state`, tự động copy `h_out -> h_in` sau mỗi tick 10 ms và reset về `0` khi bấm `F8` pause/resume hoặc chuyển bài.
  - **Training:** Truncated Backpropagation Through Time (TBPTT) với chunk sequence 64–128 bước (0.64s–1.28s) trên Kaggle DDP.

---

## Tier 3 — Vượt trần Behavioral Cloning (DAgger & RL trên `OsuAuto.Host`)

### 3.1 Closed-loop DAgger (Dataset Aggregation)
- **Vấn đề của BC thuần:** Khi model dự đoán lệch con trỏ 10 px hoặc bấm sớm/trễ 1 tick ngoài đời thực, ảnh chụp màn hình bước tiếp theo rơi vào trạng thái *chưa từng thấy trong tập Auto replay* (covariate shift), dễ dẫn tới trượt cả dây stream hoặc fail (notelock).
- **Quy trình DAgger:**
  1. Chạy checkpoint tốt nhất từ Tier 1/2 tự chơi toàn bộ pool map khó trong `OsuAuto.Host` (giả lập latency ngẫu nhiên `0–30 ms` tương ứng `--delay 0..3`).
  2. Tự động cắt các đoạn xảy ra **Miss / Meh / Ok / mất combo** hoặc lệch tâm > 15 px.
  3. Tại các trạng thái lệch đó, truy vấn tọa độ con trỏ & thời điểm bấm chuẩn từ Auto replay / beatmap ground-truth để gắn nhãn hồi phục (recovery labels).
  4. Trộn `20%–30%` dữ liệu DAgger vào tập train gốc và fine-tune LR nhỏ (`5e-5` – `1e-4`) trong 5–10 epochs.
- **Kỳ vọng:** Xóa phần lớn lỗi notelock/trượt dây và tăng mạnh khả năng tự cứu combo khi gặp latency biến động.

### 3.2 Offline-to-Online RL Fine-tuning (PPO / AWR)
- **Thiết kế môi trường:** Tận dụng trực tiếp `OsuAuto.Host` (120 Hz headless simulator) đã có trong repo làm vector environment song song.
- **Reward shaping theo tick 10 ms:**
  - Judge reward: `Great (+1.0)`, `Ok (+0.3)`, `Meh (-0.2)`, `Miss (-2.5)`, `LargeTickMiss (-1.0)`, bonus giữ combo.
  - Dense aim/rhythm reward: `-λ_dist * d(cursor, active_target)` khi tới gần hit time, phạt rung/nhấp thừa (`extra press penalty`).
  - **KL / BC regularization:** Cộng thêm `-β * KL(π_θ || π_BC)` (hoặc Advantage-Weighted Regression — AWR) để policy không phá vỡ chuyển động mượt tự nhiên học được từ Auto.
- **Ước lượng tài nguyên & rủi ro:**
  - Thu thập rollout từ `OsuAuto.Host` (C# .NET) nên chạy worker song song trên CPU/Windows hoặc Linux container, cập nhật policy trên GPU.
  - Cần giữ cố định độ trễ quan sát `--delay 1..3` khi train RL để tránh overfit vào `delay=0` phi thực tế.

---

## Tài liệu tham chiếu liên quan
- [configs/v5.yaml](../configs/v5.yaml) — Cấu hình train Tier 1 (`FrameNetV5`)
- [py/src/osu_auto/models.py](../py/src/osu_auto/models.py) — Kiến trúc `FrameNet` (v4) và `FrameNetV5` (v5)
- [py/src/osu_auto/train_joint.py](../py/src/osu_auto/train_joint.py) — Pipeline train hỗ trợ PyTorch DDP & AMP FP16
