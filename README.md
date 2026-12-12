# osu-vision-agent

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-huyvux3005%2Fosu--vision--agent%20(v4.0)-yellow)](https://huggingface.co/huyvux3005/osu-vision-agent/tree/v4.0)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-osu--auto--v4--project--minimalist-blue)](https://huggingface.co/datasets/huyvux3005/osu-auto-v4-project-minimalist)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle%20Dataset-5.94%20GiB-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/huyv12345/osu-auto-v4-project-minimalist)

Agent AI chơi **osu!lazer** (standard mode) trực tiếp từ hình ảnh màn hình (pixels-only) ở tần số **100 Hz**, không đọc bộ nhớ game hay file beatmap khi thi đấu. Cứ mỗi 10 ms, mô hình nhận 4 frame grayscale `160x120` gần nhất của playfield và dự đoán tọa độ con trỏ `(x, y)` cùng xác suất nhấn/giữ phím (`press`, `down`).

Dự án phát triển trên nền tảng kiến trúc [`TareHimself/osu-auto`](https://github.com/TareHimself/osu-auto) (MIT), bổ sung pipeline huấn luyện/resume trên **Kaggle Dual T4 (`FP16`)**, sửa lỗi đồng bộ timestamp trong `FrameRing` khi chơi thực tế, và **viết lại toàn bộ engine chơi game live bằng Rust** ([`play/runner-rs/`](play/runner-rs)).

---

## Dataset & Trọng số mô hình (`joint_v4`)

- **Kaggle Dataset**: [`huyv12345/osu-auto-v4-project-minimalist`](https://www.kaggle.com/datasets/huyv12345/osu-auto-v4-project-minimalist) (`5.94 GiB`, 182 exports / 1,473,142 frames render từ Autoplay với skin `[NM] Project Minimalist`)
- **Hugging Face Dataset**: [`huyvux3005/osu-auto-v4-project-minimalist`](https://huggingface.co/datasets/huyvux3005/osu-auto-v4-project-minimalist)
- **Hugging Face Model (`joint_v4`, tag [`v4.0`](https://huggingface.co/huyvux3005/osu-vision-agent/tree/v4.0))**: [`huyvux3005/osu-vision-agent`](https://huggingface.co/huyvux3005/osu-vision-agent) (`joint_best.onnx` + `joint_best.onnx.data`, `joint_best.pt`, `joint_best.json`, `MANIFEST.sha256`).
- **Training Logs & Metrics**: Lưu đầy đủ trong [`results/joint_v4/`](results/joint_v4) (`config.json`, `history.json`, `evals.json`, `run_summary.json`, `MANIFEST.sha256`).

---

## Kết quả thực nghiệm (`joint_v4`)

Cấu hình chuẩn tại [`configs/v4.yaml`](configs/v4.yaml), huấn luyện **40 epochs** trên **2× NVIDIA Tesla T4** (`--batch 128 --chunk-gb 3 --amp-dtype fp16 --lr 3e-4`, tổng thời gian `20,769s` ~ 5.77 giờ):

### 1. Validation & ONNX Parity ([`results/joint_v4/history.json`](results/joint_v4/history.json), [`run_summary.json`](results/joint_v4/run_summary.json))

| Chỉ số | Giá trị đạt được | Ghi chú |
|---|---|---|
| `val_mean_px` (best aim — Epoch 39) | **11.23 px** | `val_median_px = 6.52 px` |
| `press_recall_tol1` (Epoch 39) | **97.99%** | `press_precision_tol1 = 91.18%` |
| `down_acc` (Epoch 39) | **98.81%** | Độ chính xác giữ phím |
| Epoch 36 (`train_loss` thấp nhất `0.4250`) | `11.59 px` mean / `6.77 px` median | `press_recall_tol1 = 97.11%`, `press_precision_tol1 = 93.04%` |
| **ONNX Export Parity** (100 real frames) | **6.67e-04 px** (aim) | Click prob max diff `1.86e-06`, attention `1.77e-06` |

### 2. Closed-loop Evaluation trong `OsuAuto.Host` ([`results/joint_v4/evals.json`](results/joint_v4/evals.json))

| Beatmap | Delay | Circle Hit Rate | Game Accuracy | Score | Max Combo |
|---|---|---|---|---|---|
| `1761111 [X]` | `0 ms` (`--delay 0`) | **99.28%** (813 Great, 6 Miss / 838) | **97.59%** | `646,822` | `322` |
| `241526 [Hard]` | `0 ms` (`--delay 0`) | **98.38%** (538 Great, 9 Miss / 557) | **97.89%** | `651,551` | `77` |
| `241526 [Hard]` *(1,200 ticks đầu)* | `20 ms` (`--delay 2`) | **100.00%** (31/31 Great) | **100.00% (SS)** | — | — |

### 3. Live `osu!lazer` & Rust Native Engine (`play/runner-rs/`)

- **Live gameplay trên `osu!lazer`** (skin `[NM] Project Minimalist`): đạt **97.55% — Grade A**.
- **Rust 100 Hz Runner Parity Verification** (500 ticks trên `joint_best.onnx` đối chiếu PyTorch):
  - **CUDA**: `3.128 ms/tick`, sai khác đầu ra tối đa so với PyTorch `2.10e-6`.
  - **CPU**: `5.812 ms/tick`, sai khác đầu ra tối đa so với PyTorch `1.80e-6`.
  - **Aim / Click parity**: sai khác tọa độ aim `0.00e0`, sai lệch trạng thái phím `0 / 500`.
  - **D3D11 Compute Shader vs OpenCV `INTER_AREA`**: `mean abs diff = 0.0035`, `max = 1`, `0` pixel lệch quá 1 đơn vị.

---

## Nâng cấp Kiến trúc Tier 1 (`FrameNetV5` — `joint_v5`) & 2×T4 DDP

Phiên bản Tier 1 (`--arch v5`, cấu hình tại [`configs/v5.yaml`](configs/v5.yaml)) cải tiến mạnh mẽ cả độ chính xác aim lẫn khả năng khóa nhịp bấm phím mà **không cần export lại dataset `v4`**, đồng thời bổ sung **PyTorch DDP thực thụ** (`torchrun`, `SyncBatchNorm`, sharding cân bằng theo số row trên mỗi GPU) và **Lộ trình Tier 2–3** tại [`docs/ROADMAP_TIER2_3.md`](docs/ROADMAP_TIER2_3.md):

- **Đầu vào đa thang thời gian & không gian:** `offsets=[0, 1, 2, 4, 8, 16]` (tầm nhìn 160 ms thay cho 30 ms) + 3 kênh sai phân thời gian `_diff_w` (10 ms / 40 ms / 160 ms) + `CoordConv` `[-1, 1]`.
- **Backbone RepVGG + Global Self-Attention:** Train đa nhánh (`3×3` + `1×1` + identity BN) và gộp toán học (`switch_to_deploy`) về 1 lớp `3×3` phẳng (`~0.99M` tham số deploy), kết hợp `GlobalContext2D` (`8×10` tokens) ở stride 16.
- **FPN Stride-4 Sub-pixel SoftArgmax (`30×40`) + Attention-Pooled Click Head:** Thay `AdaptiveAvgPool2d((3, 4))` (làm mờ approach circle) bằng pooling trực tiếp theo bản đồ attention `att4`/`att8` kèm global stats & sub-pixel offset `[-1, +1]` ô lưới.

### So sánh `joint_v4` (`FrameNet`) vs `joint_v5` (`FrameNetV5`, 40 epochs 2×T4 DDP)

| Chỉ số | `joint_v4` (`FrameNet`) | `joint_v5` (`FrameNetV5`) | Cải thiện |
|---|---|---|---|
| Tham số (train / deploy) | `2,417,348` (~9.69 MB ONNX) | **`1,056,838` train / `992,710` deploy** (~4.29 MB ONNX) | **Gọn hơn ~2.4×**, ít overfit hơn |
| Phân bổ tham số | `65.2%` ở `heads` MLP (`1.58M`), `34.8%` Conv+Aim | **`84.0%`** ở Backbone + `ctx` + FPN, chỉ `16.0%` ở `click_head` | Dồn dung lượng vào xử lý không gian–thời gian |
| Cấu hình train | 40e, `stack=4` (`0..3`), `--batch 128` (`20,769s`) | 40e, `offsets=0,1,2,4,8,16`, **2×T4 DDP** (`--batch 128`/GPU = global `256`, `24,829s`) | GPU0 `82.95%` / GPU1 `82.83%` util (`4.9 GiB` VRAM/GPU) |
| `val_mean_px` (best) | `11.23 px` (Ep 39) | **`7.94 px`** (Ep 38) | **-29.3% sai số aim** |
| `val_median_px` (best) | `6.52 px` (Ep 39) | **`4.73 px`** (Ep 38) | **-27.5% sai số aim** |
| `press_precision_tol1` | `91.18%` (Ep 39) / `93.04%` (Ep 36) | **`96.30%`** (Ep 38) | **Giảm >2x false-positive click** |
| `press_recall_tol1` | `97.99%` (Ep 39) | **`98.13%`** (Ep 39) | Nhạy hơn ở vùng nhịp dày |
| `down_acc` (giữ phím/slider) | `98.81%` (Ep 39) | **`99.71%`** (Ep 39) | **Giảm 4.1x lỗi giữ phím (`1.19% → 0.29%`)** |
| ONNX parity (100 real frames) | `6.67e-04 px` | **`2.29e-04 px`** (click prob `2.27e-07`, att `4.32e-07`) | Export opset 18, `attention_hw = [30, 40]` |
| Closed-loop `1761111 [X]` (`delay=0`) | `97.59%` acc (`813 Great`, `6 Miss`) | **`97.67%` acc** (`817 Great`, `60 LargeTickHit`) | Chính xác timing tốt hơn (`837/838` presses) |
| Closed-loop `241526 [Hard]` (`delay=0`) | `97.89%` acc (`98.38%` hit, `651,551`) | **`99.40%` acc** (`99.28%` hit, **`796,270`**, **`0` LargeTickMiss**) | **Vượt cả tham chiếu tác giả (`98.9%`)** |
| Closed-loop Spinner RPM (`d0` / `d2`) | — | **`672.3` RPM** (`100% SS`) / **`539.3` RPM** | Vượt tham chiếu tác giả (`650` / `530` RPM) |
| Rust `verify` 500 ticks (`CUDA` / `CPU`) | `3.128 ms` / `5.812 ms` | **`3.135 ms`** / **`4.294 ms`** (`0/500` key mismatch) | **Nhanh hơn 26% trên CPU**, sẵn sàng 100 Hz |

> Log & kết quả chi tiết của `joint_v5` lưu tại [`results/joint_v5/`](results/joint_v5) (`config.json`, `history.json`, `evals.json`, `benchmark_summary.json`, `run_summary.json`, `MANIFEST.sha256`).

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
  maps[Ranked + Synthetic Maps] --> host[host: Headless osu!lazer Export]
  host --> exp[160x120 Frames + Labels]
  exp --> train[train_joint: FrameNet AMP/FP16]
  train --> onnx[ONNX Export + Parity Check]
  onnx --> runner[play/runner-rs: WGC + D3D11 + ORT + SendInput @ 100 Hz]
  runner --> lazer[Live osu!lazer]
```

### Mô hình `FrameNet` (~2.4M tham số)

```mermaid
flowchart LR
  f[4 Frames 160x120 Grayscale] --> conv[Conv Stack]
  conv --> s8[Stride 8 Map 15x20]
  conv --> s16[Stride 16 Map]
  s8 --> score[Score Cells]
  s16 --> score
  lat[Latency Input ms] --> score
  score --> sm[Softmax: Attention-weighted Mean] --> xy[Aim x, y]
  s16 --> mlp[Pool + MLP] --> click[Press & Down Logits]
  lat --> mlp
```

- **Soft-argmax aim**: Kết hợp không gian 15×20 giữ cấu trúc vị trí và cho độ chính xác dưới 1 ô lưới, kèm loss attention kéo phân phối về quanh mục tiêu.
- **Latency conditioning**: Cấp tham số độ trễ `0..40 ms` khi train; lúc chơi thật runner truyền tuổi frame (`frame_age + infer_ms + latency_extra`) giúp AI bù trễ.
- **Tối ưu huấn luyện (`train_joint.py`)**: Hỗ trợ `--amp-dtype fp16` với `GradScaler` (chạy ổn định trên Kaggle Tesla T4), `--resume`, `--save-last`, `--max-minutes`, đếm `skipped_steps`, và đồng bộ `torch.cuda.synchronize()` khi đo thời gian.

---

## Cấu trúc thư mục

```text
configs/          Cấu hình YAML cho export và training (v4.yaml, v5.yaml)
docs/             Lộ trình nâng cấp Tier 2–3 (ROADMAP_TIER2_3.md)
py/               Pipeline Python: synth/ranked maps, export_jobs, train_joint (DDP), evaluate, export_onnx
play/
  ├── runner-rs/  Engine live gameplay viết bằng Rust (WGC + D3D11 shader + ORT + SendInput 100 Hz)
  ├── overlay/    Stream overlay HTML/SSE cho OBS (--overlay)
  └── README.md   Hướng dẫn build, cấu hình và chạy engine Rust
host/             C# OsuAuto.Host điều khiển qua ZeroMQ để export dataset & eval closed-loop
lazer/            Submodule Git: nhánh osu!lazer hỗ trợ headless host (TareHimself/osu-ml)
data/jobs/        Danh sách job map chuẩn (v3_all.json)
results/          Log & kết quả đánh giá đã kiểm chứng (joint_v4/, joint_v5/)
```

*(Thư mục `play/runner/` và `play/shell/` dùng C++ của bản gốc đã được loại bỏ để sử dụng hoàn toàn engine Rust tại `play/runner-rs/`.)*

---

## Cài đặt & Sử dụng nhanh

### 1. Môi trường Python & Host

```powershell
git clone --recurse-submodules https://github.com/Huyvux12/osu-vision-agent
cd osu-vision-agent

# Build headless host (nếu tự export dataset hoặc chạy eval closed-loop)
dotnet build host/OsuAuto.slnx -c Release

# Đồng bộ môi trường Python
cd py
uv sync
```

### 2. Tự tạo dataset hoặc tải dataset có sẵn

- **Cách nhanh nhất**: Tải dataset đã export sẵn (182 runs, skin `[NM] Project Minimalist`) từ [Kaggle](https://www.kaggle.com/datasets/huyv12345/osu-auto-v4-project-minimalist) hoặc [Hugging Face](https://huggingface.co/datasets/huyvux3005/osu-auto-v4-project-minimalist).
- **Hoặc tự sinh từ đầu** (chạy trong `py/`):

```powershell
uv run python -m osu_auto.synth --config ../configs/v4.yaml
uv run python -m osu_auto.maps --fetch ../data/jobs/v3_all.json
uv run python -m osu_auto.export_jobs --config ../configs/v4.yaml
```

### 3. Huấn luyện & Xuất ONNX (`py/`)

```powershell
# Trên GPU hỗ trợ bf16 (RTX 30/40+):
uv run python -m osu_auto.train_joint --config ../configs/v4.yaml

# Tier 1 FrameNetV5 Multi-GPU DDP trên 2× NVIDIA Tesla T4 (Kaggle FP16):
torchrun --standalone --nproc_per_node=2 -m osu_auto.train_joint --config ../configs/v5.yaml --sync-bn

# Hoặc chạy single-GPU v4 trên T4:
uv run python -m osu_auto.train_joint --config ../configs/v4.yaml --batch 128 --chunk-gb 3 --amp-dtype fp16 --lr 3e-4

# Xuất lại ONNX nếu cần:
uv run python -m osu_auto.export_onnx ../data/models/joint_v5/joint_best.pt
```

### 4. Chạy game live với Rust Engine

Xem hướng dẫn chi tiết tại [`play/README.md`](play/README.md):

```powershell
# Build Rust runner
powershell -ExecutionPolicy Bypass -File play\runner-rs\build.ps1

# Cách A: tải trực tiếp trọng số pre-trained (tag v4.0) từ Hugging Face vào data/models/current/
uv run --with huggingface_hub python -c "from huggingface_hub import snapshot_download; snapshot_download('huyvux3005/osu-vision-agent', revision='v4.0', allow_patterns=['joint_best.*'], local_dir='data/models/current')"

# Hoặc Cách B: promote model vừa train từ data/models/joint_v4 vào data/models/current/
cd py && uv run python -m osu_auto.promote joint_v4 && cd ..

# Chạy live (nhấn F8 để bật/tắt AI trong osu!lazer, F9 để thoát)
.\play\runner-rs\target\release\osu-auto-runner.exe play
```

---

## Lưu ý sử dụng & Bản quyền

- Dự án chỉ phục vụ mục đích nghiên cứu học máy và thị giác máy tính. **Không sử dụng để chơi online hoặc submit điểm xếp hạng.** Chỉ chạy offline trên map local hoặc chế độ luyện tập.
