use crate::meta::ModelMeta;
use ort::ep;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct ModelOutput {
    pub x: f64,
    pub y: f64,
    pub press_logit: f64,
    pub down_logit: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AttentionShape {
    pub h: usize,
    pub w: usize,
}

pub struct Model {
    session: Session,
    frames: Vec<f32>,
    aux: [f32; 2],
    frames_shape: [usize; 4],
    aux_shape: [usize; 2],
    has_attention: bool,
    attention: Vec<f32>,
    attention_shape: AttentionShape,
}

fn find_repo_venv_ort() -> Option<(PathBuf, Option<PathBuf>)> {
    let mut dirs = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.to_path_buf());
        }
    }
    for start in dirs {
        for anc in start.ancestors() {
            let capi = anc.join("py/.venv/Lib/site-packages/onnxruntime/capi");
            let dll = capi.join("onnxruntime.dll");
            if dll.is_file() {
                let torch_lib = anc.join("py/.venv/Lib/site-packages/torch/lib");
                return Some((dll, torch_lib.is_dir().then_some(torch_lib)));
            }
        }
    }
    None
}

fn prepend_path_dirs(dirs: &[&Path]) {
    let existing = std::env::var_os("PATH").unwrap_or_default();
    let mut joined = std::ffi::OsString::new();
    for d in dirs {
        joined.push(d.as_os_str());
        joined.push(";");
    }
    joined.push(existing);
    std::env::set_var("PATH", joined);
}

pub fn init_ort_env(cuda: bool) -> Result<ort::environment::Environment, String> {
    let dylib_path = if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            Some(pb)
        } else {
            return Err(format!("ORT_DYLIB_PATH does not exist: {}", pb.display()));
        }
    } else if let Some((dll, torch_lib)) = find_repo_venv_ort() {
        if let Some(capi_dir) = dll.parent() {
            let mut dirs = vec![capi_dir];
            if let Some(ref tl) = torch_lib {
                dirs.push(tl.as_path());
            }
            prepend_path_dirs(&dirs);
            if cuda {
                let _ = ep::cuda::preload_dylibs(torch_lib.as_deref(), torch_lib.as_deref());
            }
        }
        Some(dll)
    } else {
        None
    };

    let env = if let Some(path) = dylib_path {
        ort::init_from(&path)
            .map_err(|e| format!("ort::init_from({}) failed: {e}", path.display()))?
            .with_name("osu-auto-runner")
            .build()
            .map_err(|e| format!("ort env build failed: {e}"))?
    } else {
        ort::init()
            .with_name("osu-auto-runner")
            .build()
            .map_err(|e| format!("ort env build failed: {e}"))?
    };
    Ok(env)
}

impl Model {
    pub fn new(onnx_path: &Path, meta: &ModelMeta, cuda: bool, warmup: bool) -> Result<Self, String> {
        let env = init_ort_env(cuda)?;

        let mut builder = Session::builder(&env)
            .map_err(|e| format!("Session::builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("with_optimization_level: {e}"))?;

        if cuda {
            builder = builder
                .with_execution_providers([ep::CUDA::default().with_tf32(false).build()])
                .map_err(|e| format!("CUDA execution provider failed: {e}"))?;
        }

        let session = builder
            .commit_from_file(onnx_path)
            .map_err(|e| format!("commit_from_file({}): {e}", onnx_path.display()))?;

        let mut has_attention = false;
        let mut attention_shape = AttentionShape::default();
        let mut attention = Vec::new();
        if session.outputs().len() > 1 {
            let out1 = &session.outputs()[1];
            if out1.name() == "attention" {
                if let Some(shape) = out1.dtype().tensor_shape() {
                    if shape.len() >= 2 {
                        let h = shape[shape.len() - 2];
                        let w = shape[shape.len() - 1];
                        if h > 0 && w > 0 {
                            attention_shape = AttentionShape {
                                h: h as usize,
                                w: w as usize,
                            };
                            attention = vec![0.0f32; attention_shape.h * attention_shape.w];
                            has_attention = true;
                        }
                    }
                }
            }
        }

        let frames_shape = [1usize, meta.stack, meta.frame_h(), meta.frame_w()];
        let frames_len = meta.stack * meta.frame_h() * meta.frame_w();
        let mut model = Self {
            session,
            frames: vec![0.0f32; frames_len],
            aux: [0.0f32, 0.0f32],
            frames_shape,
            aux_shape: [1, 2],
            has_attention,
            attention,
            attention_shape,
        };

        if warmup {
            for _ in 0..20 {
                let _ = model.run(0.0)?;
            }
        }
        Ok(model)
    }

    pub fn frames_mut(&mut self) -> &mut [f32] {
        &mut self.frames
    }

    pub fn frames(&self) -> &[f32] {
        &self.frames
    }

    pub fn attention(&self) -> &[f32] {
        &self.attention
    }

    pub fn attention_shape(&self) -> AttentionShape {
        self.attention_shape
    }

    pub fn run(&mut self, latency_aux: f32) -> Result<(ModelOutput, f64), String> {
        self.aux[0] = latency_aux;
        let t0 = Instant::now();
        let f_ref = TensorRef::from_array_view((self.frames_shape, self.frames.as_slice()))
            .map_err(|e| format!("frames TensorRef: {e}"))?;
        let a_ref = TensorRef::from_array_view((self.aux_shape, self.aux.as_slice()))
            .map_err(|e| format!("aux TensorRef: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![f_ref, a_ref])
            .map_err(|e| format!("session.run: {e}"))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (_, out0) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("extract out[0]: {e}"))?;
        if out0.len() < 4 {
            return Err(format!("expected >= 4 outputs, got {}", out0.len()));
        }
        if self.has_attention && outputs.len() > 1 {
            if let Ok((_, att)) = outputs[1].try_extract_tensor::<f32>() {
                let n = att.len().min(self.attention.len());
                self.attention[..n].copy_from_slice(&att[..n]);
            }
        }

        Ok((
            ModelOutput {
                x: out0[0] as f64,
                y: out0[1] as f64,
                press_logit: out0[2] as f64,
                down_logit: out0[3] as f64,
            },
            ms,
        ))
    }
}
