use crate::frame_ring::{now_seconds, FrameRing, FRAME_PIXELS};
use crate::processor::{D3dDevice, GpuProcessor};
use crate::window::{window_geometry, WindowGeometry};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use windows::core::{IInspectable, Interface, Result as WinResult, HSTRING};
use windows::Foundation::{EventRegistrationToken, TimeSpan, TypedEventHandler};
use windows::Graphics::Capture::{
    Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession,
};
use windows::Graphics::DirectX::DirectXPixelFormat;
use windows::Graphics::DirectX::Direct3D11::IDirect3DDevice;
use windows::Graphics::SizeInt32;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
use windows::Win32::System::WinRT::Direct3D11::{
    CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess,
};
use windows::Win32::System::WinRT::Graphics::Capture::IGraphicsCaptureItemInterop;
use windows::Win32::System::WinRT::RoGetActivationFactory;

const MIN_INTERVAL_S: f64 = 0.002;
const GEOMETRY_EVERY: u64 = 120;

struct CallbackState {
    hwnd_raw: isize,
    ring: Arc<FrameRing>,
    winrt_device: IDirect3DDevice,
    processor: GpuProcessor,
    geometry: Arc<Mutex<WindowGeometry>>,
    pool_size: SizeInt32,
    frames: u64,
    last_t: f64,
    fps_t0: f64,
    fps_bits: Arc<AtomicU64>,
}

// SAFETY: `CallbackState` is stored inside a `Mutex<CallbackState>` and WinRT/D3D11 COM interfaces
// created with free-threaded / multithreaded apartment support are safe to move/access under lock.
unsafe impl Send for CallbackState {}

pub struct WgcSource {
    geometry: Arc<Mutex<WindowGeometry>>,
    fps_bits: Arc<AtomicU64>,
    session: GraphicsCaptureSession,
    pool: Direct3D11CaptureFramePool,
    token: EventRegistrationToken,
}

impl WgcSource {
    pub fn new(hwnd: HWND, ring: Arc<FrameRing>) -> Result<Self, String> {
        let dev = D3dDevice::new()?;
        let dxgi = dev.dxgi_device()?;
        let inspectable = unsafe {
            CreateDirect3D11DeviceFromDXGIDevice(&dxgi)
                .map_err(|e| format!("CreateDirect3D11DeviceFromDXGIDevice: {e}"))?
        };
        let winrt_device: IDirect3DDevice = inspectable
            .cast()
            .map_err(|e| format!("cast IDirect3DDevice: {e}"))?;

        let processor = GpuProcessor::new(dev)?;

        let class_name = HSTRING::from("Windows.Graphics.Capture.GraphicsCaptureItem");
        let interop: IGraphicsCaptureItemInterop = unsafe {
            RoGetActivationFactory(&class_name)
                .map_err(|e| format!("RoGetActivationFactory GraphicsCaptureItem: {e}"))?
        };
        let item: GraphicsCaptureItem = unsafe {
            interop
                .CreateForWindow(hwnd)
                .map_err(|e| format!("CreateForWindow failed: {e}"))?
        };

        let geom = window_geometry(hwnd);
        let geometry = Arc::new(Mutex::new(geom));
        let pool_size = item.Size().map_err(|e| format!("item.Size: {e}"))?;
        let pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &winrt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            pool_size,
        )
        .map_err(|e| format!("CreateFreeThreaded: {e}"))?;

        let fps_bits = Arc::new(AtomicU64::new(0.0f64.to_bits()));
        let state = Arc::new(Mutex::new(CallbackState {
            hwnd_raw: hwnd.0 as isize,
            ring,
            winrt_device,
            processor,
            geometry: Arc::clone(&geometry),
            pool_size,
            frames: 0,
            last_t: 0.0,
            fps_t0: now_seconds(),
            fps_bits: Arc::clone(&fps_bits),
        }));

        let state_cb = Arc::clone(&state);
        let token = pool
            .FrameArrived(&TypedEventHandler::<Direct3D11CaptureFramePool, IInspectable>::new(
                move |sender, _| -> WinResult<()> {
                    if let Some(pool) = sender.as_ref() {
                        handle_frame(pool, &state_cb);
                    }
                    Ok(())
                },
            ))
            .map_err(|e| format!("pool.FrameArrived: {e}"))?;

        let session = pool
            .CreateCaptureSession(&item)
            .map_err(|e| format!("CreateCaptureSession: {e}"))?;
        let _ = session.SetIsCursorCaptureEnabled(false);
        let _ = session.SetIsBorderRequired(false);
        let _ = session.SetMinUpdateInterval(TimeSpan { Duration: 0 });
        session
            .StartCapture()
            .map_err(|e| format!("StartCapture: {e}"))?;

        Ok(Self {
            geometry,
            fps_bits,
            session,
            pool,
            token,
        })
    }

    pub fn fps(&self) -> f64 {
        f64::from_bits(self.fps_bits.load(Ordering::Relaxed))
    }

    pub fn geometry(&self) -> WindowGeometry {
        *self.geometry.lock().expect("geometry mutex poisoned")
    }
}

impl Drop for WgcSource {
    fn drop(&mut self) {
        let _ = self.pool.RemoveFrameArrived(self.token);
        let _ = self.session.Close();
        let _ = self.pool.Close();
    }
}

fn handle_frame(pool: &Direct3D11CaptureFramePool, state_mtx: &Mutex<CallbackState>) {
    let Ok(mut frame) = pool.TryGetNextFrame() else {
        return;
    };
    while let Ok(newer) = pool.TryGetNextFrame() {
        frame = newer;
    }

    let t = now_seconds();
    let Ok(mut st) = state_mtx.lock() else {
        return;
    };
    if t - st.last_t < MIN_INTERVAL_S {
        return;
    }
    st.last_t = t;

    if let Ok(size) = frame.ContentSize() {
        if size.Width != st.pool_size.Width || size.Height != st.pool_size.Height {
            st.pool_size = size;
            let _ = pool.Recreate(
                &st.winrt_device,
                DirectXPixelFormat::B8G8R8A8UIntNormalized,
                2,
                size,
            );
        }
    }

    let Ok(surface) = frame.Surface() else {
        return;
    };
    let Ok(access) = surface.cast::<IDirect3DDxgiInterfaceAccess>() else {
        return;
    };
    let Ok(texture) = (unsafe { access.GetInterface::<ID3D11Texture2D>() }) else {
        return;
    };

    let crop = st.geometry.lock().expect("geometry mutex poisoned").bx;
    let mut out = Box::new([0u8; FRAME_PIXELS]);
    if let Err(e) = st.processor.process_into(&texture, crop, &mut out) {
        eprintln!("[capture] gpu process failed: {e}");
        return;
    }
    st.ring.push(t, out);

    st.frames += 1;
    if st.frames % GEOMETRY_EVERY == 0 {
        let dt = (t - st.fps_t0).max(1e-6);
        let fps = (GEOMETRY_EVERY as f64) / dt;
        st.fps_bits.store(fps.to_bits(), Ordering::Relaxed);
        st.fps_t0 = t;
        let hwnd = HWND(st.hwnd_raw as *mut core::ffi::c_void);
        *st.geometry.lock().expect("geometry mutex poisoned") = window_geometry(hwnd);
    }
}
