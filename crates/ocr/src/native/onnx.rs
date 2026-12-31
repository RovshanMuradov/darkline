//! Zero-dependency ONNX protobuf parser (subset needed for PP-OCRv6 graphs).
//!
//! Parses `ModelProto` -> `GraphProto` -> nodes, attributes, and FP32/FP16/INT64/INT32
//! initializers with strict bounds checking and zero `unsafe`.

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub(crate) enum AttrValue {
    Float(f32),
    Int(i64),
    String(String),
    Tensor(Tensor),
    Ints(Vec<i64>),
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, AttrValue>,
}

impl Node {
    pub fn attr_i(&self, name: &str) -> Option<i64> {
        match self.attrs.get(name) { Some(AttrValue::Int(v)) => Some(*v), _ => None }
    }
    pub fn attr_f(&self, name: &str) -> Option<f32> {
        match self.attrs.get(name) { Some(AttrValue::Float(v)) => Some(*v), _ => None }
    }
    pub fn attr_s(&self, name: &str) -> Option<&str> {
        match self.attrs.get(name) { Some(AttrValue::String(s)) => Some(s.as_str()), _ => None }
    }
    pub fn attr_ints(&self, name: &str) -> Option<&[i64]> {
        match self.attrs.get(name) { Some(AttrValue::Ints(v)) => Some(v.as_slice()), _ => None }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32,
}

#[derive(Clone, Debug)]
pub(crate) struct Tensor {
    pub dims: Vec<usize>,
    pub data: TensorData,
}

impl Tensor {
    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data { TensorData::F32(v) => Some(v.as_slice()), _ => None }
    }
    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.data { TensorData::I64(v) => Some(v.as_slice()), _ => None }
    }
    pub fn scalar_f32(&self) -> Option<f32> {
        let s = self.as_f32()?;
        (s.len() == 1).then(|| s[0])
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Graph {
    pub opset: i64,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
}

/// Parse an ONNX `ModelProto` byte buffer into a `Graph` with `Identity` nodes collapsed
/// and `Constant` nodes folded into `initializers`. Returns `None` on malformed protobuf
/// or unsupported data types so the caller cleanly falls back to `rten::Model`.
pub(crate) fn parse_onnx(bytes: &[u8]) -> Option<Graph> {
    let mut r = Reader::new(bytes);
    let mut graph_slice = None;
    let mut opset = 0i64;
    while !r.is_eof() {
        match r.read_tag()? {
            (7, 2) => graph_slice = Some(r.read_bytes()?),
            (8, 2) => {
                let (domain, version) = parse_opset_import(r.read_bytes()?)?;
                if domain.is_empty() {
                    opset = version;
                }
            }
            (_, wire) => r.skip(wire)?,
        }
    }
    parse_graph(graph_slice?, opset)
}

fn parse_opset_import(bytes: &[u8]) -> Option<(String, i64)> {
    let mut r = Reader::new(bytes);
    let (mut domain, mut version) = (String::new(), 0i64);
    while !r.is_eof() {
        match r.read_tag()? {
            (1, 2) => domain = r.read_string()?,
            (2, 0) => version = r.read_varint()? as i64,
            (_, wire) => r.skip(wire)?,
        }
    }
    Some((domain, version))
}

fn parse_graph(bytes: &[u8], opset: i64) -> Option<Graph> {
    let mut r = Reader::new(bytes);
    let (mut raw_nodes, mut initializers, mut inputs, mut outputs) = (Vec::new(), HashMap::new(), Vec::new(), Vec::new());

    while !r.is_eof() {
        match r.read_tag()? {
            (1, 2) => raw_nodes.push(parse_node(r.read_bytes()?)?),
            (5, 2) => {
                let (name, tensor) = parse_tensor(r.read_bytes()?)?;
                initializers.insert(name, tensor);
            }
            (11, 2) => inputs.push(parse_value_info_name(r.read_bytes()?)?),
            (12, 2) => outputs.push(parse_value_info_name(r.read_bytes()?)?),
            (_, wire) => r.skip(wire)?,
        }
    }

    // Collapse Identity chains and fold Constant nodes into initializers.
    // Bound total alias expansion when a long name has many short aliases.
    let mut alias: HashMap<String, String> = HashMap::new();
    let mut budget = bytes.len();
    let mut resolve = |name: &mut String, alias: &HashMap<String, String>| {
        if let Some(target) = alias.get(name) {
            budget = budget.checked_sub(target.len())?;
            name.clone_from(target);
        }
        Some(())
    };

    let mut nodes = Vec::with_capacity(raw_nodes.len());
    for mut n in raw_nodes {
        for inp in &mut n.inputs {
            resolve(inp, &alias)?;
        }
        if n.op_type == "Identity" {
            alias.insert(n.outputs.pop()?, n.inputs.pop()?);
        } else if n.op_type == "Constant" && let Some(AttrValue::Tensor(t)) = n.attrs.remove("value") {
            initializers.insert(n.outputs.pop()?, t);
        } else {
            nodes.push(n);
        }
    }
    for out in &mut outputs {
        resolve(out, &alias)?;
    }

    let inputs = inputs.into_iter().filter(|n| !initializers.contains_key(n)).collect();
    Some(Graph { opset, inputs, outputs, nodes, initializers })
}

fn parse_value_info_name(bytes: &[u8]) -> Option<String> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    while !r.is_eof() {
        match r.read_tag()? {
            (1, 2) => name = r.read_string()?,
            (_, wire) => r.skip(wire)?,
        }
    }
    Some(name)
}

fn parse_node(bytes: &[u8]) -> Option<Node> {
    let mut r = Reader::new(bytes);
    let (mut inputs, mut outputs, mut op_type, mut attrs) = (Vec::new(), Vec::new(), String::new(), HashMap::new());
    while !r.is_eof() {
        match r.read_tag()? {
            (1, 2) => inputs.push(r.read_string()?),
            (2, 2) => outputs.push(r.read_string()?),
            (4, 2) => op_type = r.read_string()?,
            (5, 2) => {
                if let Some((k, v)) = parse_attribute(r.read_bytes()?)? {
                    attrs.insert(k, v);
                }
            }
            (7, 2) => {
                if !r.read_bytes()?.is_empty() {
                    return None; // Custom operator domain.
                }
            }
            (_, wire) => r.skip(wire)?,
        }
    }

    // Only admit the operand signatures implemented by these kernels.
    let arity = match op_type.as_str() {
        "Constant" => 0..=0,
        "Conv" => 2..=3,
        "Concat" => 2..=4,
        "Add" | "ConvTranspose" | "Div" | "MatMul" | "Mul" | "Pow" | "Reshape" | "Sub" => 2..=2,
        "Resize" => 3..=3,
        "Slice" => 4..=5,
        "BatchNormalization" => 5..=5,
        _ => 1..=1,
    };
    if !arity.contains(&inputs.len()) || outputs.len() != 1 || outputs[0].is_empty() {
        return None;
    }
    Some(Node { op_type, inputs, outputs, attrs })
}

fn parse_attribute(bytes: &[u8]) -> Option<Option<(String, AttrValue)>> {
    let mut r = Reader::new(bytes);
    let (mut name, mut attr_type) = (String::new(), 0i64);
    let (mut f_val, mut i_val, mut s_val, mut t_val) = (None, None, None, None);
    let mut ints = Vec::new();

    while !r.is_eof() {
        match r.read_tag()? {
            (1, 2) => name = r.read_string()?,
            (2, 5) => f_val = Some(r.read_f32()?),
            (3, 0) => i_val = Some(r.read_varint()? as i64),
            (4, 2) => s_val = Some(r.read_bytes()?.to_vec()),
            (5, 2) => t_val = Some(parse_tensor(r.read_bytes()?)?.1),
            (7, 2) => {
                if !r.read_bytes()?.len().is_multiple_of(4) {
                    return None;
                }
            }
            (8, 0) => ints.push(r.read_varint()? as i64),
            (8, 2) => r.read_packed_varints(|v| { ints.push(v as i64); Some(()) })?,
            (20, 0) => attr_type = r.read_varint()? as i64,
            (_, wire) => r.skip(wire)?,
        }
    }

    let inferred = if attr_type != 0 {
        attr_type
    } else if f_val.is_some() { 1 }
    else if i_val.is_some() { 2 }
    else if s_val.is_some() { 3 }
    else if t_val.is_some() { 4 }
    else if !ints.is_empty() { 7 }
    else { return Some(None); };

    let val = match inferred {
        1 => AttrValue::Float(f_val.unwrap_or(0.0)),
        2 => AttrValue::Int(i_val.unwrap_or(0)),
        3 => AttrValue::String(String::from_utf8(s_val.unwrap_or_default()).ok()?),
        4 => AttrValue::Tensor(t_val?),
        7 => AttrValue::Ints(ints),
        _ => return Some(None),
    };
    Some(Some((name, val)))
}

fn decode_raw<const N: usize, T>(raw: &[u8], expected: usize, f: impl Fn([u8; N]) -> T) -> Option<Vec<T>> {
    if raw.len() != expected.checked_mul(N)? {
        return None;
    }
    Some(raw.as_chunks::<N>().0.iter().map(|&ch| f(ch)).collect())
}

fn parse_tensor(bytes: &[u8]) -> Option<(String, Tensor)> {
    let mut r = Reader::new(bytes);
    let (mut dims, mut data_type, mut name, mut raw_data) = (Vec::new(), 0i32, String::new(), None);
    let (mut float_data, mut int32_data, mut int64_data) = (Vec::new(), Vec::new(), Vec::new());

    while !r.is_eof() {
        match r.read_tag()? {
            (1, 0) => dims.push(usize::try_from(r.read_varint()? as i64).ok()?),
            (1, 2) => r.read_packed_varints(|v| { dims.push(usize::try_from(v as i64).ok()?); Some(()) })?,
            (2, 0) => data_type = r.read_varint()? as i32,
            (4, 5) => float_data.push(r.read_f32()?),
            (4, 2) => {
                let b = r.read_bytes()?;
                if !b.len().is_multiple_of(4) { return None; }
                float_data.extend(b.as_chunks::<4>().0.iter().map(|&ch| f32::from_le_bytes(ch)));
            }
            (5, 0) => int32_data.push(r.read_varint()? as i32),
            (5, 2) => r.read_packed_varints(|v| { int32_data.push(v as i32); Some(()) })?,
            (7, 0) => int64_data.push(r.read_varint()? as i64),
            (7, 2) => r.read_packed_varints(|v| { int64_data.push(v as i64); Some(()) })?,
            (8, 2) => name = r.read_string()?,
            (9, 2) => raw_data = Some(r.read_bytes()?),
            (_, wire) => r.skip(wire)?,
        }
    }

    // Resize can have an empty ROI vector; matrices and conv weights need positive dims.
    if dims != [0] && dims.contains(&0) {
        return None;
    }
    let expected: usize = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;

    let data = match data_type {
        1 => TensorData::F32(match raw_data {
            Some(raw) => decode_raw::<4, _>(raw, expected, f32::from_le_bytes)?,
            None if float_data.len() == expected => float_data,
            None => return None,
        }),
        10 => TensorData::F32(match raw_data {
            Some(raw) => decode_raw::<2, _>(raw, expected, |ch| f16_to_f32(u16::from_le_bytes(ch)))?,
            None if int32_data.len() == expected => int32_data.into_iter().map(|x| f16_to_f32(x as u16)).collect(),
            None => return None,
        }),
        7 => TensorData::I64(match raw_data {
            Some(raw) => decode_raw::<8, _>(raw, expected, i64::from_le_bytes)?,
            None if int64_data.len() == expected => int64_data,
            None => return None,
        }),
        6 => {
            if let Some(raw) = raw_data {
                if raw.len() != expected.checked_mul(4)? { return None; }
            } else if int32_data.len() != expected {
                return None;
            }
            TensorData::I32
        }
        _ => return None,
    };
    Some((name, Tensor { dims, data }))
}

/// Convert IEEE 754 binary16 bits to `f32`.
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let (mut m, mut e) = (mant, 127 - 14u32);
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp as u32) + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }
    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }
    fn read_varint(&mut self) -> Option<u64> {
        let (mut out, mut shift) = (0u64, 0u32);
        while shift < 64 {
            let b = *self.buf.get(self.pos)?;
            self.pos += 1;
            out |= ((b & 0x7f) as u64) << shift;
            if (b & 0x80) == 0 {
                return Some(out);
            }
            shift += 7;
        }
        None
    }
    fn read_tag(&mut self) -> Option<(u32, u8)> {
        let v = self.read_varint()?;
        Some(((v >> 3) as u32, (v & 7) as u8))
    }
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let s = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }
    fn read_bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.read_varint()?).ok()?;
        self.take(len)
    }
    fn read_packed_varints(&mut self, mut push: impl FnMut(u64) -> Option<()>) -> Option<()> {
        let mut sub = Reader::new(self.read_bytes()?);
        while !sub.is_eof() {
            push(sub.read_varint()?)?;
        }
        Some(())
    }
    fn read_string(&mut self) -> Option<String> {
        std::str::from_utf8(self.read_bytes()?).ok().map(str::to_string)
    }
    fn read_f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn skip(&mut self, wire: u8) -> Option<()> {
        match wire {
            0 => self.read_varint().map(|_| ()),
            1 => self.take(8).map(|_| ()),
            2 => self.read_bytes().map(|_| ()),
            5 => self.take(4).map(|_| ()),
            _ => None,
        }
    }
}
