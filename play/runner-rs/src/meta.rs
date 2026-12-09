use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct ModelMeta {
    #[serde(default = "default_stack")]
    pub stack: usize,
    #[serde(default)]
    pub offsets: Vec<usize>,
    #[serde(default)]
    pub latency_max_ms: f64,
    #[serde(default = "default_frame_hw")]
    pub frame_hw: [usize; 2],
    #[serde(default)]
    pub outputs: Option<usize>,
    #[serde(default)]
    pub attention_hw: Option<[usize; 2]>,
}

fn default_stack() -> usize {
    4
}

fn default_frame_hw() -> [usize; 2] {
    [120, 160]
}

impl ModelMeta {
    pub fn frame_h(&self) -> usize {
        self.frame_hw[0]
    }

    pub fn frame_w(&self) -> usize {
        self.frame_hw[1]
    }

    /// Frame k of the stack is the one nearest t_latest - steps[k] * spacing, oldest first.
    pub fn steps(&self) -> Vec<usize> {
        if self.offsets.is_empty() {
            (0..self.stack).rev().collect()
        } else {
            self.offsets.iter().copied().rev().collect()
        }
    }
}

pub fn load_meta(path: &Path) -> Result<ModelMeta, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid json in {}: {e}", path.display()))
}

pub fn model_label(onnx_path: &Path, is_default: bool) -> String {
    let parent = onnx_path.parent().unwrap_or_else(|| Path::new("."));
    let mut label = parent
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    if let Ok(text) = fs::read_to_string(parent.join("source.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(run) = v.get("run").and_then(|r| r.as_str()) {
                label.push_str(&format!(" ({run})"));
            }
        }
    }
    if is_default {
        label
    } else {
        format!("{label} [{}]", onnx_path.display())
    }
}
