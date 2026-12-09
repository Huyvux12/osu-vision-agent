# Play (`play/runner-rs`)

Engine chạy live bằng **Rust** điều khiển **osu!lazer** ở tần số **100 Hz**, không có Python trong vòng lặp inference: capture cửa sổ game bằng Windows Graphics Capture (WGC), xử lý ảnh bằng D3D11 compute shader (`cs_5_0`), chạy ONNX Runtime (`CUDA` hoặc `--cpu`), và gửi tọa độ chuột + phím `Z`/`X` qua Win32 `SendInput`.

> Engine Rust này thay thế bản C++ cũ và triển khai lại cùng giao thức timing, shader downsample, `FrameRing` (anchor theo timestamp frame mới nhất `ts[-1]`), giải mã soft-argmax, `KeyExecutor`, focus guard và SSE stream overlay của [`py/src/osu_auto/play.py`](../py/src/osu_auto/play.py).

## Yêu cầu

- **Windows 10/11 x64**
- **Rust toolchain** (Cargo + `rustc`, khuyên dùng MSVC hoặc GNU-LLVM)
- **ONNX Runtime shared library** (`onnxruntime.dll`):
  - Tự động tìm trong `py/.venv/Lib/site-packages/onnxruntime/capi/` nếu đã cài môi trường Python, hoặc chỉ định biến môi trường `ORT_DYLIB_PATH`.
  - Nếu dùng GPU CUDA: cần driver NVIDIA + thư viện CUDA/cuDNN (tự nhận qua `py/.venv/Lib/site-packages/torch/lib` nếu có), hoặc dùng cờ `--cpu` để chạy hoàn toàn trên CPU.
- **osu!lazer** chạy ở chế độ **Windowed** hoặc **Borderless**, sử dụng đúng **skin đã train** (với `joint_v4` là `[NM] Project Minimalist`).

## Build

Từ thư mục gốc repo:

```powershell
# Cách 1: script build (tự nhận diện toolchain hệ thống hoặc portable Rust trong data/.rust nếu có)
powershell -ExecutionPolicy Bypass -File play\runner-rs\build.ps1

# Cách 2: build trực tiếp bằng Cargo hệ thống
cd play\runner-rs
cargo build --release
```

File thực thi sau khi build nằm tại:
- `play\runner-rs\target\release\osu-auto-runner.exe` (MSVC / target mặc định)
- hoặc `play\runner-rs\target\x86_64-pc-windows-gnullvm\release\osu-auto-runner.exe` (nếu build qua target `x86_64-pc-windows-gnullvm` trong `build.ps1`)

## Chuẩn bị model

Đặt checkpoint/ONNX vào `data/models/current/` bằng script promote (từ thư mục `py/`):

```powershell
cd py
uv run python -m osu_auto.promote joint_v4
```

Lệnh này copy `joint_best.onnx`, `joint_best.onnx.data` và `joint_best.json` vào `data/models/current/` — đường dẫn mặc định khi chạy lệnh `play` mà không truyền tham số model.

## Chạy game (`play`)

Từ thư mục gốc repo:

```powershell
# Mặc định load data/models/current/joint_best.onnx trên CUDA
.\play\runner-rs\target\release\osu-auto-runner.exe play

# Hoặc truyền đường dẫn model cụ thể và chạy trên CPU
.\play\runner-rs\target\release\osu-auto-runner.exe play data\models\joint_v4\joint_best.onnx --cpu
```

### Điều khiển khi chơi
1. Mở `osu!lazer` ở chế độ **Windowed** hoặc **Borderless**, chọn map và bấm vào cửa sổ game.
2. Nhấn **F8** để bật hoặc tạm dừng AI.
3. Nhấn **F9** để thoát runner.

**Focus guard**: Runner chỉ gửi chuột/phím khi cửa sổ `osu!` đang active (foreground). Nếu mất focus (Alt+Tab hoặc bấm ra ngoài), runner tự nhả toàn bộ phím đang giữ để tránh kẹt phím.

### Tùy chọn dòng lệnh cho `play`

| Tùy chọn | Ý nghĩa |
|---|---|
| `[MODEL]` | Đường dẫn tới file `.onnx` (mặc định `data/models/current/joint_best.onnx`) |
| `--window <PREFIX>` | Tiền tố tiêu đề cửa sổ game (mặc định `osu!`) |
| `--start-now` | Chạy ngay khi khởi động thay vì chờ nhấn F8 |
| `--duration <S>` | Tự dừng và thoát sau `S` giây hoạt động |
| `--no-inject` | Chạy capture + inference + log nhưng không gửi chuột/phím thật |
| `--cpu` | Chạy ONNX Runtime trên CPU thay vì CUDA (~5.8 ms/tick với `joint_v4`) |
| `--buttons <MODE>` | Kiểu input nút bấm (mặc định `keyboard`) |
| `--keys <PAIR>` | Cặp phím bấm (mặc định `zx`) |
| `--latency-extra <MS>` | Độ trễ bù thêm (ms) truyền vào đầu vào `aux` của model (mặc định `8.0`) |
| `--log-dir <DIR>` | Thư mục lưu log phiên chơi (mặc định `data/play_logs`) |
| `--mask <x,y,w,h>` | Che đen một vùng trên frame `160x120` (có thể truyền nhiều lần) |
| `--mask-hud` | Tự động che các thành phần HUD mặc định của osu!lazer (thanh máu, góc phải, đáy giữa) |
| `--overlay [PORT]` | Bật web server SSE cho stream overlay tại `http://127.0.0.1:<PORT>/` (mặc định `7270`) |
| `--overlay-dir <DIR>` | Thư mục chứa file giao diện overlay (mặc định `play/overlay`) |

## Stream Overlay (`play/overlay`)

Khi chạy kèm `--overlay`, runner mở HTTP + SSE server tại `http://127.0.0.1:7270/` để nhúng vào OBS (**Browser Source**, kích thước gợi ý `540x900`, nền trong suốt):
- Hiển thị frame `160x120` grayscale model nhìn thấy kèm heatmap attention và điểm aim.
- Biểu đồ xác suất `press` / `down` trong 3 giây gần nhất, đèn phím `Z`/`X`, frame age, capture FPS và thời gian inference.
- Hỗ trợ query string trên URL: `?scale=1.5`, `?hide=keys,stats,about`.

## Kiểm thử & Gỡ lỗi (`verify`, `shader-test`, `capture`)

| Lệnh | Chức năng |
|---|---|
| `osu-auto-runner verify <model.onnx> <fixture_dir> [cuda\|cpu]` | Đối chiếu output ONNX, tọa độ aim và trạng thái phím giữa Rust và PyTorch trên fixture |
| `osu-auto-runner shader-test <dir>` | Đối chiếu D3D11 compute shader grayscale + area downsample với `expected.npy` của OpenCV |
| `osu-auto-runner capture <prefix> <seconds> [out.pgm]` | Chụp thử cửa sổ game qua WGC + D3D11 shader và lưu ảnh cuối ra PGM |

Tạo fixture kiểm thử từ thư mục `py/`:

```powershell
uv run python -m osu_auto.make_runner_fixture <frame_export_dir> <out_dir> --model <checkpoint.pt>
uv run python -m osu_auto.make_shader_fixture <out_dir>   # cần đang mở osu!lazer
```

## Xử lý sự cố thường gặp

- **AI di chuyển đúng nhưng miss hết / không bấm đúng nhịp**: Kiểm tra xem `osu!lazer` đã bật đúng skin đã train chưa (`[NM] Project Minimalist` cho `joint_v4`), vì skin khác (ví dụ `Argon` mặc định) làm thay đổi hoàn toàn hình ảnh hitcircle/approach circle.
- **Không tìm thấy cửa sổ hoặc bấm không ăn**: Chuyển `osu!lazer` từ Exclusive Fullscreen sang **Windowed** hoặc **Borderless**; đảm bảo tiêu đề cửa sổ bắt đầu bằng `osu!` (hoặc truyền `--window`).
- **Tụt FPS / crash driver GPU khi vừa quay video (OBS NVENC) vừa chơi trên laptop VRAM nhỏ (4 GB)**: Chạy runner với cờ `--cpu` để giảm tải VRAM/SM cho GPU và giới hạn FPS game (ví dụ `Limit4x`).
