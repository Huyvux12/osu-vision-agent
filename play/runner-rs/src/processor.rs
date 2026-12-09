use crate::frame_ring::{GrayFrame, FRAME_H, FRAME_PIXELS, FRAME_W};
use crate::window::Crop;
use std::ptr::{copy_nonoverlapping, null};
use windows::core::{Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D_DRIVER_TYPE_HARDWARE};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Buffer, ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext,
    ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView, D3D11_BIND_CONSTANT_BUFFER,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_DESC,
    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAPPED_SUBRESOURCE,
    D3D11_MAP_READ, D3D11_SDK_VERSION, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGIDevice;

const SHADER_SRC: &[u8] = br#"
cbuffer Params : register(b0) {
    int2 origin;
    int2 size;
    int2 bounds;
    int2 pad;
};
Texture2D<float4> src : register(t0);
RWTexture2D<unorm float> dst : register(u0);

uint gray(int2 p) {
    float3 v = src.Load(int3(clamp(p, int2(0, 0), bounds - 1), 0)).rgb;
    uint3 c = (uint3)round(v * 255.0);
    return (c.r * 4899u + c.g * 9617u + c.b * 1868u + 8192u) >> 14;
}

[numthreads(16, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint w, h;
    dst.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    float2 scale = float2(size) / float2(w, h);
    float2 lo = float2(id.xy) * scale;
    float2 hi = lo + scale;
    int2 i0 = (int2)floor(lo);
    int2 i1 = (int2)ceil(hi);
    float sum = 0;
    for (int y = i0.y; y < i1.y; ++y) {
        float wy = min(hi.y, y + 1.0) - max(lo.y, (float)y);
        for (int x = i0.x; x < i1.x; ++x) {
            float wx = min(hi.x, x + 1.0) - max(lo.x, (float)x);
            sum += wx * wy * gray(origin + int2(x, y));
        }
    }
    dst[id.xy] = floor(sum / (scale.x * scale.y) + 0.5) / 255.0;
}
"#;

#[repr(C)]
struct Params {
    origin: [i32; 2],
    size: [i32; 2],
    bounds: [i32; 2],
    pad: [i32; 2],
}

pub struct D3dDevice {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
}

impl D3dDevice {
    pub fn new() -> Result<Self, String> {
        let mut device = None;
        let mut context = None;
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                None,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .map_err(|e| format!("D3D11CreateDevice failed: {e}"))?;
        }
        Ok(Self {
            device: device.ok_or("D3D11CreateDevice returned null device")?,
            context: context.ok_or("D3D11CreateDevice returned null context")?,
        })
    }

    pub fn dxgi_device(&self) -> Result<IDXGIDevice, String> {
        self.device
            .cast::<IDXGIDevice>()
            .map_err(|e| format!("cast IDXGIDevice failed: {e}"))
    }
}

const SLOTS: usize = 2;

pub struct GpuProcessor {
    dev: D3dDevice,
    shader: ID3D11ComputeShader,
    params: ID3D11Buffer,
    output: ID3D11Texture2D,
    output_view: ID3D11UnorderedAccessView,
    staging: [ID3D11Texture2D; SLOTS],
    next_slot: usize,
}

impl GpuProcessor {
    pub fn new(dev: D3dDevice) -> Result<Self, String> {
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let hr = unsafe {
            D3DCompile(
                SHADER_SRC.as_ptr() as *const core::ffi::c_void,
                SHADER_SRC.len(),
                PCSTR(b"gray_area\0".as_ptr()),
                None,
                None,
                PCSTR(b"main\0".as_ptr()),
                PCSTR(b"cs_5_0\0".as_ptr()),
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = hr {
            let msg = if let Some(err_blob) = errors {
                unsafe {
                    let s = std::slice::from_raw_parts(
                        err_blob.GetBufferPointer() as *const u8,
                        err_blob.GetBufferSize(),
                    );
                    String::from_utf8_lossy(s).into_owned()
                }
            } else {
                e.to_string()
            };
            return Err(format!("shader compile failed: {msg}"));
        }
        let code_blob = code.ok_or("D3DCompile returned empty blob")?;
        let mut shader: Option<ID3D11ComputeShader> = None;
        unsafe {
            let bytecode = std::slice::from_raw_parts(
                code_blob.GetBufferPointer() as *const u8,
                code_blob.GetBufferSize(),
            );
            dev.device
                .CreateComputeShader(bytecode, None, Some(&mut shader))
                .map_err(|e| format!("CreateComputeShader: {e}"))?;
        }
        let shader = shader.ok_or("CreateComputeShader returned null")?;

        let bd = D3D11_BUFFER_DESC {
            ByteWidth: std::mem::size_of::<Params>() as u32,
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let mut params: Option<ID3D11Buffer> = None;
        unsafe {
            dev.device
                .CreateBuffer(&bd, None, Some(&mut params))
                .map_err(|e| format!("CreateBuffer: {e}"))?;
        }
        let params = params.ok_or("CreateBuffer returned null")?;

        let mut td = D3D11_TEXTURE2D_DESC {
            Width: FRAME_W as u32,
            Height: FRAME_H as u32,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut output: Option<ID3D11Texture2D> = None;
        unsafe {
            dev.device
                .CreateTexture2D(&td, None, Some(&mut output))
                .map_err(|e| format!("CreateTexture2D output: {e}"))?;
        }
        let output = output.ok_or("output texture null")?;

        let mut output_view: Option<ID3D11UnorderedAccessView> = None;
        unsafe {
            dev.device
                .CreateUnorderedAccessView(&output, None, Some(&mut output_view))
                .map_err(|e| format!("CreateUnorderedAccessView: {e}"))?;
        }
        let output_view = output_view.ok_or("output uav null")?;

        td.Usage = D3D11_USAGE_STAGING;
        td.BindFlags = 0;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
        let mut s0: Option<ID3D11Texture2D> = None;
        let mut s1: Option<ID3D11Texture2D> = None;
        unsafe {
            dev.device
                .CreateTexture2D(&td, None, Some(&mut s0))
                .map_err(|e| format!("CreateTexture2D staging[0]: {e}"))?;
            dev.device
                .CreateTexture2D(&td, None, Some(&mut s1))
                .map_err(|e| format!("CreateTexture2D staging[1]: {e}"))?;
        }
        let staging = [
            s0.ok_or("staging[0] null")?,
            s1.ok_or("staging[1] null")?,
        ];

        Ok(Self {
            dev,
            shader,
            params,
            output,
            output_view,
            staging,
            next_slot: 0,
        })
    }

    pub fn process_into(
        &mut self,
        source: &ID3D11Texture2D,
        crop: Crop,
        out: &mut GrayFrame,
    ) -> Result<(), String> {
        let mut sd = D3D11_TEXTURE2D_DESC::default();
        unsafe {
            source.GetDesc(&mut sd);
        }
        let mut view: Option<ID3D11ShaderResourceView> = None;
        unsafe {
            self.dev
                .device
                .CreateShaderResourceView(source, None, Some(&mut view))
                .map_err(|e| format!("CreateShaderResourceView: {e}"))?;
        }
        let view = view.ok_or("srv null")?;

        let p = Params {
            origin: [crop.x, crop.y],
            size: [crop.w, crop.h],
            bounds: [sd.Width as i32, sd.Height as i32],
            pad: [0, 0],
        };
        unsafe {
            self.dev.context.UpdateSubresource(
                &self.params,
                0,
                None,
                &p as *const Params as *const core::ffi::c_void,
                0,
                0,
            );

            self.dev.context.CSSetShader(&self.shader, None);
            let cbs = [Some(self.params.clone())];
            self.dev.context.CSSetConstantBuffers(0, Some(&cbs));
            let srvs = [Some(view)];
            self.dev.context.CSSetShaderResources(0, Some(&srvs));
            let uavs = [Some(self.output_view.clone())];
            self.dev.context.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), Some(null()));
            self.dev.context.Dispatch((FRAME_W as u32 + 15) / 16, (FRAME_H as u32 + 7) / 8, 1);

            // Unbind views cleanly
            let no_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
            let no_uav: [Option<ID3D11UnorderedAccessView>; 1] = [None];
            self.dev.context.CSSetShaderResources(0, Some(&no_srv));
            self.dev.context.CSSetUnorderedAccessViews(0, 1, Some(no_uav.as_ptr()), Some(null()));
        }

        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % SLOTS;
        unsafe {
            self.dev.context.CopyResource(&self.staging[slot], &self.output);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.dev
                .context
                .Map(&self.staging[slot], 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| format!("Map staging failed: {e}"))?;
            let pitch = mapped.RowPitch as usize;
            let src_ptr = mapped.pData as *const u8;
            for row in 0..FRAME_H {
                copy_nonoverlapping(
                    src_ptr.add(row * pitch),
                    out.as_mut_ptr().add(row * FRAME_W),
                    FRAME_W,
                );
            }
            self.dev.context.Unmap(&self.staging[slot], 0);
        }
        Ok(())
    }

    pub fn run_synthetic_bgra_test(
        width: u32,
        height: u32,
        bgra: &[u8],
        crop: Crop,
    ) -> Result<GrayFrame, String> {
        let dev = D3dDevice::new()?;
        let mut proc = GpuProcessor::new(D3dDevice {
            device: dev.device.clone(),
            context: dev.context.clone(),
        })?;
        let td = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: bgra.as_ptr() as *const core::ffi::c_void,
            SysMemPitch: width * 4,
            SysMemSlicePitch: 0,
        };
        let mut tex: Option<ID3D11Texture2D> = None;
        unsafe {
            proc.dev
                .device
                .CreateTexture2D(&td, Some(&init), Some(&mut tex))
                .map_err(|e| format!("CreateTexture2D synthetic: {e}"))?;
        }
        let tex = tex.ok_or("synthetic tex null")?;
        let mut out = [0u8; FRAME_PIXELS];
        proc.process_into(&tex, crop, &mut out)?;
        Ok(out)
    }
}
