# Osu-AI-Reinforcement-Learning-Agent

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-huyvux3005%2Fosu--auto--joint--v4%20(v4.0)-yellow)](https://huggingface.co/huyvux3005/osu-auto-joint-v4/tree/v4.0)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-osu--auto--v4--project--minimalist-blue)](https://huggingface.co/datasets/huyvux3005/osu-auto-v4-project-minimalist)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle%20Dataset-5.94%20GiB-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/huyv12345/osu-auto-v4-project-minimalist)

Agent AI chơi **osu!lazer** (standard mode) trực tiếp từ hình ảnh màn hình (pixels-only) ở tần số **100 Hz**, không đọc bộ nhớ game hay file beatmap khi thi đấu. Cứ mỗi 10 ms, mô hình nhận 4 frame grayscale `160x120` gần nhất của playfield và dự đoán tọa độ con trỏ `(x, y)` cùng xác suất nhấn/giữ phím (`press`, `down`).

Dự án phát triển trên nền tảng kiến trúc [`TareHimself/osu-auto`](https://github.com/TareHimself/osu-auto) (MIT), bổ sung pipeline huấn luyện/resume trên **Kaggle Dual T4 (`FP16`)**, sửa lỗi đồng bộ timestamp trong `FrameRing` khi chơi thực tế, và **viết lại toàn bộ engine chơi game live bằng Rust** ([`play/runner-rs/`](play/runner-rs)).

---

## Dataset & Trọng số mô hình (`joint_v4`)

- **Kaggle Dataset**: [`huyv12345/osu-auto-v4-project-minimalist`](https://www.kaggle.com/datasets/huyv12345/osu-auto-v4-project-minimalist) (`5.94 GiB`, 182 exports / 1,473,142 frames render từ Autoplay với skin `[NM] Project Minimalist`)
- **Hugging Face Dataset**: [`huyvux3005/osu-auto-v4-project-minimalist`](https://huggingface.co/datasets/huyvux3005/osu-auto-v4-project-minimalist)
- **Hugging Face Model (`joint_v4`, tag [`v4.0`](https://huggingface.co/huyvux3005/osu-auto-joint-v4/tree/v4.0))**: [`huyvux3005/osu-auto-joint-v4`](https://huggingface.co/huyvux3005/osu-auto-joint-v4) (`joint_best.onnx` + `joint_best.onnx.data`, `joint_best.pt`, `joint_best.json`, `MANIFEST.sha256`).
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
configs/          Cấu hình YAML cho export và training (v4.yaml)
py/               Pipeline Python: synth/ranked maps, export_jobs, train_joint, evaluate, export_onnx
play/
  ├── runner-rs/  Engine live gameplay viết bằng Rust (WGC + D3D11 shader + ORT + SendInput 100 Hz)
  ├── overlay/    Stream overlay HTML/SSE cho OBS (--overlay)
  └── README.md   Hướng dẫn build, cấu hình và chạy engine Rust
host/             C# OsuAuto.Host điều khiển qua ZeroMQ để export dataset & eval closed-loop
lazer/            Submodule Git: nhánh osu!lazer hỗ trợ headless host (TareHimself/osu-ml)
data/jobs/        Danh sách job map chuẩn (v3_all.json)
results/joint_v4/ Log & kết quả đánh giá đã kiểm chứng của model joint_v4
```

*(Thư mục `play/runner/` và `play/shell/` dùng C++ của bản gốc đã được loại bỏ để sử dụng hoàn toàn engine Rust tại `play/runner-rs/`.)*

---

## Cài đặt & Sử dụng nhanh

### 1. Môi trường Python & Host

```powershell
git clone --recurse-submodules https://github.com/Huyvux12/Osu-AI-Reinforcement-Learning-Agent
cd Osu-AI-Reinforcement-Learning-Agent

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

# Trên Kaggle / GPU Turing (2x T4 FP16, tiết kiệm VRAM với chunk-gb 3):
uv run python -m osu_auto.train_joint --config ../configs/v4.yaml --batch 128 --chunk-gb 3 --amp-dtype fp16 --lr 3e-4

# Xuất lại ONNX nếu cần:
uv run python -m osu_auto.export_onnx ../data/models/joint_v4/joint_best.pt
```

### 4. Chạy game live với Rust Engine

Xem hướng dẫn chi tiết tại [`play/README.md`](play/README.md):

```powershell
# Build Rust runner
powershell -ExecutionPolicy Bypass -File play\runner-rs\build.ps1

# Cách A: tải trực tiếp trọng số pre-trained (tag v4.0) từ Hugging Face vào data/models/current/
uv run --with huggingface_hub python -c "from huggingface_hub import snapshot_download; snapshot_download('huyvux3005/osu-auto-joint-v4', revision='v4.0', allow_patterns=['joint_best.*'], local_dir='data/models/current')"

# Hoặc Cách B: promote model vừa train từ data/models/joint_v4 vào data/models/current/
cd py && uv run python -m osu_auto.promote joint_v4 && cd ..

# Chạy live (nhấn F8 để bật/tắt AI trong osu!lazer, F9 để thoát)
.\play\runner-rs\target\release\osu-auto-runner.exe play
```

---

## Lưu ý sử dụng & Bản quyền

- Dự án chỉ phục vụ mục đích nghiên cứu học máy và thị giác máy tính. **Không sử dụng để chơi online hoặc submit điểm xếp hạng.** Chỉ chạy offline trên map local hoặc chế độ luyện tập.
- **Ghi nhận đóng góp**: Mã nguồn gốc kiến trúc `FrameNet`, pipeline `OsuAuto.Host` và synthetic map generator thuộc về [`TareHimself/osu-auto`](https://github.com/TareHimself/osu-auto) ([MIT License](LICENSE)) và fork [`TareHimself/osu-ml`](https://github.com/TareHimself/osu-ml). Nhóm phát triển bổ sung tối ưu train Kaggle T4 (`FP16`, checkpoint resume), fix `FrameRing` timestamp anchor, bộ dataset `[NM] Project Minimalist` và engine Rust `play/runner-rs`.
