use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct NpyArray {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl NpyArray {
    pub fn as_u8(&self) -> Result<&[u8], String> {
        if self.descr != "|u1" && self.descr != "u1" {
            return Err(format!("expected |u1 npy, got {}", self.descr));
        }
        Ok(&self.data)
    }

    pub fn as_i32_vec(&self) -> Result<Vec<i32>, String> {
        if self.descr != "<i4" {
            return Err(format!("expected <i4 npy, got {}", self.descr));
        }
        Ok(self
            .data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn as_f32_vec(&self) -> Result<Vec<f32>, String> {
        if self.descr != "<f4" {
            return Err(format!("expected <f4 npy, got {}", self.descr));
        }
        Ok(self
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn as_f64_vec(&self) -> Result<Vec<f64>, String> {
        if self.descr != "<f8" {
            return Err(format!("expected <f8 npy, got {}", self.descr));
        }
        Ok(self
            .data
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }
}

pub fn load_npy(path: &Path) -> Result<NpyArray, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("invalid npy magic in {}", path.display()));
    }
    let major = bytes[6];
    let (header_len, offset) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(format!("truncated v{major} npy header in {}", path.display()));
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12usize)
        }
        _ => return Err(format!("unsupported npy version {major}")),
    };
    if bytes.len() < offset + header_len {
        return Err(format!("truncated npy header in {}", path.display()));
    }
    let header = std::str::from_utf8(&bytes[offset..offset + header_len])
        .map_err(|e| format!("non-utf8 npy header: {e}"))?;

    let descr = extract_quoted_field(header, "descr")
        .ok_or_else(|| format!("missing descr in npy header: {header}"))?;
    let shape = extract_shape(header)
        .ok_or_else(|| format!("missing shape in npy header: {header}"))?;
    let data = bytes[offset + header_len..].to_vec();
    Ok(NpyArray { descr, shape, data })
}

fn extract_quoted_field(header: &str, key: &str) -> Option<String> {
    let idx = header.find(key)?;
    let rest = &header[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[quote.len_utf8()..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_shape(header: &str) -> Option<Vec<usize>> {
    let idx = header.find("shape")?;
    let rest = &header[idx + 5..];
    let open = rest.find('(')?;
    let close = rest[open + 1..].find(')')?;
    let inside = &rest[open + 1..open + 1 + close];
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            dims.push(t.parse::<usize>().ok()?);
        }
    }
    Some(dims)
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if (c & 1) != 0 { 0xEDB8_8320u32 ^ (c >> 1) } else { c >> 1 };
            }
            t[i as usize] = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFFu32
}

pub fn npy_bytes(descr: &str, shape: &str, payload: &[u8]) -> Vec<u8> {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + payload.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

pub fn matrix_f64_npy(values: &[f64], rows: usize, cols: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    npy_bytes("<f8", &format!("({rows}, {cols})"), &payload)
}

/// Fixed-width UTF-32 little-endian strings (`<U<width>`), matching numpy/npz.h.
pub fn strings_npy(values: &[&str], width: usize) -> Vec<u8> {
    let mut payload = vec![0u8; values.len() * width * 4];
    for (i, s) in values.iter().enumerate() {
        for (j, ch) in s.chars().take(width).enumerate() {
            let off = (i * width + j) * 4;
            payload[off..off + 4].copy_from_slice(&(ch as u32).to_le_bytes());
        }
    }
    npy_bytes(&format!("<U{width}"), &format!("({},)", values.len()), &payload)
}

/// Uncompressed ZIP archive readable by `numpy.load`.
pub fn write_npz(path: &Path, entries: &[(&str, Vec<u8>)]) -> Result<(), String> {
    let mut file_bytes: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();

    for &(name, ref data) in entries {
        let offset = file_bytes.len() as u32;
        let crc = crc32(data);
        let size = data.len() as u32;
        let name_b = name.as_bytes();
        let name_len = name_b.len() as u16;

        file_bytes.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        file_bytes.extend_from_slice(&20u16.to_le_bytes());
        file_bytes.extend_from_slice(&0u16.to_le_bytes());
        file_bytes.extend_from_slice(&0u16.to_le_bytes());
        file_bytes.extend_from_slice(&0u16.to_le_bytes());
        file_bytes.extend_from_slice(&0x21u16.to_le_bytes());
        file_bytes.extend_from_slice(&crc.to_le_bytes());
        file_bytes.extend_from_slice(&size.to_le_bytes());
        file_bytes.extend_from_slice(&size.to_le_bytes());
        file_bytes.extend_from_slice(&name_len.to_le_bytes());
        file_bytes.extend_from_slice(&0u16.to_le_bytes());
        file_bytes.extend_from_slice(name_b);
        file_bytes.extend_from_slice(data);

        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x21u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_b);
    }

    let central_offset = file_bytes.len() as u32;
    let central_size = central.len() as u32;
    let count = entries.len() as u16;

    let f = File::create(path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&file_bytes).map_err(|e| e.to_string())?;
    w.write_all(&central).map_err(|e| e.to_string())?;
    w.write_all(&0x0605_4b50u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&0u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&0u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&count.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&count.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&central_size.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&central_offset.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&0u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_npy_and_npz_roundtrip_structure() {
        let mat = matrix_f64_npy(&[1.0, 2.0, 3.0, 4.0], 2, 2);
        assert_eq!(&mat[..6], b"\x93NUMPY");
        let cols = strings_npy(&["t", "x"], 12);
        let tmp = std::env::temp_dir().join("osu_auto_runner_test_roundtrip.npz");
        write_npz(&tmp, &[("trace.npy", mat), ("columns.npy", cols)]).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        assert_eq!(&bytes[..4], &0x0403_4b50u32.to_le_bytes());
        let _ = std::fs::remove_file(&tmp);
    }
}
