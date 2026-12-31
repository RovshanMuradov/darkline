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
        match self.attrs.get(name) {
            Some(AttrValue::Int(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn attr_f(&self, name: &str) -> Option<f32> {
        match self.attrs.get(name) {
            Some(AttrValue::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn attr_s(&self, name: &str) -> Option<&str> {
        match self.attrs.get(name) {
            Some(AttrValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn attr_ints(&self, name: &str) -> Option<&[i64]> {
        match self.attrs.get(name) {
            Some(AttrValue::Ints(v)) => Some(v.as_slice()),
            _ => None,
        }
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
        match &self.data {
            TensorData::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.data {
            TensorData::I64(v) => Some(v.as_slice()),
            _ => None,
        }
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
    let mut graph_slice: Option<&[u8]> = None;
    let mut opset: i64 = 0;

    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (7, 2) => graph_slice = Some(r.read_bytes()?),
            (8, 2) => {
                let sub = r.read_bytes()?;
                let (domain, version) = parse_opset_import(sub)?;
                if domain.is_empty() {
                    opset = version;
                }
            }
            _ => r.skip(wire)?,
        }
    }

    let gbytes = graph_slice?;
    parse_graph(gbytes, opset)
}

fn parse_opset_import(bytes: &[u8]) -> Option<(String, i64)> {
    let mut r = Reader::new(bytes);
    let mut domain = String::new();
    let mut version = 0i64;
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (1, 2) => domain = r.read_string()?,
            (2, 0) => version = r.read_varint()? as i64,
            _ => r.skip(wire)?,
        }
    }
    Some((domain, version))
}

fn parse_graph(bytes: &[u8], opset: i64) -> Option<Graph> {
    let mut r = Reader::new(bytes);
    let mut raw_nodes = Vec::new();
    let mut initializers = HashMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();

    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (1, 2) => raw_nodes.push(parse_node(r.read_bytes()?)?),
            (5, 2) => {
                let (name, tensor) = parse_tensor(r.read_bytes()?)?;
                initializers.insert(name, tensor);
            }
            (11, 2) => inputs.push(parse_value_info_name(r.read_bytes()?)?),
            (12, 2) => outputs.push(parse_value_info_name(r.read_bytes()?)?),
            _ => r.skip(wire)?,
        }
    }

    // Collapse Identity chains and fold Constant nodes into initializers.
    let mut alias: HashMap<String, String> = HashMap::new();
    // Nodes are in topological order, so an Identity's input is already resolved.
    // Bound the total expansion when a long name has many short aliases.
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
            continue;
        }
        if n.op_type == "Constant" && let Some(AttrValue::Tensor(t)) = n.attrs.remove("value") {
            initializers.insert(n.outputs.pop()?, t);
            continue;
        }
        nodes.push(n);
    }

    for out in &mut outputs {
        resolve(out, &alias)?;
    }

    // Filter out initializers from graph inputs (opset < 9 sometimes lists them in both).
    let inputs: Vec<String> = inputs.into_iter().filter(|n| !initializers.contains_key(n)).collect();

    Some(Graph { opset, inputs, outputs, nodes, initializers })
}

fn parse_value_info_name(bytes: &[u8]) -> Option<String> {
    let mut r = Reader::new(bytes);
    let mut name = String::new();
    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (1, 2) => name = r.read_string()?,
            _ => r.skip(wire)?,
        }
    }
    Some(name)
}

fn parse_node(bytes: &[u8]) -> Option<Node> {
    let mut r = Reader::new(bytes);
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut op_type = String::new();
    let mut attrs = HashMap::new();

    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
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
            _ => r.skip(wire)?,
        }
    }

    // The matchers index fixed operands directly. Only admit the signatures
    // implemented by these kernels, including the single-output forms of pool and BN.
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
    let mut name = String::new();
    let mut attr_type = 0i64;
    let mut f_val: Option<f32> = None;
    let mut i_val: Option<i64> = None;
    let mut s_val: Option<Vec<u8>> = None;
    let mut t_val: Option<Tensor> = None;
    let mut ints = Vec::new();

    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (1, 2) => name = r.read_string()?,
            (2, 5) => f_val = Some(r.read_f32()?),
            (3, 0) => i_val = Some(r.read_varint()? as i64),
            (4, 2) => s_val = Some(r.read_bytes()?.to_vec()),
            (5, 2) => t_val = Some(parse_tensor(r.read_bytes()?)?.1),
            (7, 2) => {
                // Unused packed floats still need a whole number of fixed32 values.
                if !r.read_bytes()?.len().is_multiple_of(4) {
                    return None;
                }
            }
            (8, 0) => ints.push(r.read_varint()? as i64),
            (8, 2) => r.read_packed_i64(&mut ints)?,
            (20, 0) => attr_type = r.read_varint()? as i64,
            _ => r.skip(wire)?,
        }
    }

    let val = match attr_type {
        1 => AttrValue::Float(f_val.unwrap_or(0.0)),
        2 => AttrValue::Int(i_val.unwrap_or(0)),
        3 => AttrValue::String(String::from_utf8(s_val.unwrap_or_default()).ok()?),
        4 => AttrValue::Tensor(t_val?),
        7 => AttrValue::Ints(ints),
        0 => {
            // Inferred when type field omitted
            if let Some(f) = f_val {
                AttrValue::Float(f)
            } else if let Some(i) = i_val {
                AttrValue::Int(i)
            } else if let Some(s) = s_val {
                AttrValue::String(String::from_utf8(s).ok()?)
            } else if let Some(t) = t_val {
                AttrValue::Tensor(t)
            } else if !ints.is_empty() {
                AttrValue::Ints(ints)
            } else {
                return Some(None);
            }
        }
        _ => return Some(None),
    };

    Some(Some((name, val)))
}

fn parse_tensor(bytes: &[u8]) -> Option<(String, Tensor)> {
    let mut r = Reader::new(bytes);
    let mut dims = Vec::new();
    let mut data_type = 0i32;
    let mut float_data = Vec::new();
    let mut int32_data = Vec::new();
    let mut int64_data = Vec::new();
    let mut name = String::new();
    let mut raw_data: Option<&[u8]> = None;

    while !r.is_eof() {
        let (field, wire) = r.read_tag()?;
        match (field, wire) {
            (1, 0) => dims.push(usize::try_from(r.read_varint()? as i64).ok()?),
            (1, 2) => {
                let mut sub = Reader::new(r.read_bytes()?);
                while !sub.is_eof() {
                    dims.push(usize::try_from(sub.read_varint()? as i64).ok()?);
                }
            }
            (2, 0) => data_type = r.read_varint()? as i32,
            (4, 5) => float_data.push(r.read_f32()?),
            (4, 2) => {
                let b = r.read_bytes()?;
                if !b.len().is_multiple_of(4) {
                    return None;
                }
                float_data.reserve(b.len() / 4);
                for &ch in b.as_chunks::<4>().0 {
                    float_data.push(f32::from_le_bytes(ch));
                }
            }
            (5, 0) => int32_data.push(r.read_varint()? as i32),
            (5, 2) => {
                let mut sub = Reader::new(r.read_bytes()?);
                while !sub.is_eof() {
                    int32_data.push(sub.read_varint()? as i32);
                }
            }
            (7, 0) => int64_data.push(r.read_varint()? as i64),
            (7, 2) => r.read_packed_i64(&mut int64_data)?,
            (8, 2) => name = r.read_string()?,
            (9, 2) => raw_data = Some(r.read_bytes()?),
            _ => r.skip(wire)?,
        }
    }

    // Resize can have an empty ROI vector. Matrices and convolution weights
    // must have a positive reduction dimension before reaching the microkernels.
    if dims != [0] && dims.contains(&0) {
        return None;
    }
    let expected: usize = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;

    let data = match data_type {
        // FLOAT (FP32)
        1 => {
            let v = if let Some(raw) = raw_data {
                if raw.len() != expected.checked_mul(4)? {
                    return None;
                }
                let mut out = Vec::with_capacity(expected);
                for &ch in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(ch));
                }
                out
            } else {
                if float_data.len() != expected {
                    return None;
                }
                float_data
            };
            TensorData::F32(v)
        }
        // FLOAT16 -> FP32
        10 => {
            let v = if let Some(raw) = raw_data {
                if raw.len() != expected.checked_mul(2)? {
                    return None;
                }
                let mut out = Vec::with_capacity(expected);
                for &ch in raw.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(ch)));
                }
                out
            } else {
                if int32_data.len() != expected {
                    return None;
                }
                int32_data.into_iter().map(|x| f16_to_f32(x as u16)).collect()
            };
            TensorData::F32(v)
        }
        // INT64
        7 => {
            let v = if let Some(raw) = raw_data {
                if raw.len() != expected.checked_mul(8)? {
                    return None;
                }
                let mut out = Vec::with_capacity(expected);
                for &ch in raw.as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(ch));
                }
                out
            } else {
                if int64_data.len() != expected {
                    return None;
                }
                int64_data
            };
            TensorData::I64(v)
        }
        // INT32
        6 => {
            if let Some(raw) = raw_data {
                if raw.len() != expected.checked_mul(4)? {
                    return None;
                }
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
            let mut m = mant;
            let mut e: u32 = 127 - 14;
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
        let mut out = 0u64;
        let mut shift = 0u32;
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

    fn read_packed_i64(&mut self, values: &mut Vec<i64>) -> Option<()> {
        let mut sub = Reader::new(self.read_bytes()?);
        while !sub.is_eof() {
            values.push(sub.read_varint()? as i64);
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
