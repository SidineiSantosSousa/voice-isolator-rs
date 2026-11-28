//! The stored tensors of an ONNX file, read by name.
//!
//! An ONNX file is a protobuf message; this walks just enough of it to reach
//! the weights (`ModelProto.graph.initializer`, and the tensors of `Constant`
//! nodes, where some exporters put them), which is all the light engines
//! need: their networks are written out in `dtln.rs` and `dfn_net.rs`, not
//! interpreted from the graph.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};

/// A float tensor of the file: its dimensions and values in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct Initializer {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Reader<'a> {
        Reader { buf, at: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .buf
                .get(self.at)
                .ok_or_else(|| anyhow!("the file ends inside a number"))?;
            self.at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("a number of the file is longer than 64 bits")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| anyhow!("the file ends inside a field"))?;
        let bytes = &self.buf[self.at..end];
        self.at = end;
        Ok(bytes)
    }

    /// The next field: its number and value, or `None` at the end.
    fn field(&mut self) -> Result<Option<(u64, Value<'a>)>> {
        if self.at >= self.buf.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Value::Fixed
            }
            2 => {
                let n = self.varint()? as usize;
                Value::Bytes(self.take(n)?)
            }
            5 => {
                self.take(4)?;
                Value::Fixed
            }
            other => bail!("unsupported protobuf wire type {other}"),
        };
        Ok(Some((key >> 3, value)))
    }
}

/// `TensorProto`: dims = 1, data_type = 2, float_data = 4, name = 8, raw_data = 9.
fn tensor(bytes: &[u8]) -> Result<Option<(String, Initializer)>> {
    const FLOAT: u64 = 1;
    let mut r = Reader::new(bytes);
    let (mut dims, mut data_type, mut name) = (vec![], 0u64, String::new());
    let (mut raw, mut floats): (Option<&[u8]>, Vec<f32>) = (None, vec![]);
    while let Some((number, value)) = r.field()? {
        match (number, value) {
            (1, Value::Varint(d)) => dims.push(d as usize),
            (1, Value::Bytes(packed)) => {
                let mut p = Reader::new(packed);
                while p.at < packed.len() {
                    dims.push(p.varint()? as usize);
                }
            }
            (2, Value::Varint(t)) => data_type = t,
            (4, Value::Bytes(packed)) => floats.extend(
                packed
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c)),
            ),
            (8, Value::Bytes(n)) => name = String::from_utf8_lossy(n).into_owned(),
            (9, Value::Bytes(b)) => raw = Some(b),
            _ => {}
        }
    }
    if data_type != FLOAT {
        return Ok(None);
    }
    let data = match raw {
        Some(b) => b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        None => floats,
    };
    let want: usize = dims.iter().product();
    if data.len() != want {
        bail!(
            "tensor {name:?} has {} values for dimensions {dims:?}",
            data.len()
        );
    }
    Ok(Some((name, Initializer { dims, data })))
}

/// `NodeProto`: output = 2, op_type = 4, attribute = 5; of a `Constant` node,
/// the float tensor of its `value` attribute (`AttributeProto`: name = 1,
/// t = 5) under the name of the node's output.
fn constant(bytes: &[u8]) -> Result<Option<(String, Initializer)>> {
    let mut r = Reader::new(bytes);
    let (mut output, mut op, mut found) = (String::new(), &[][..], None);
    while let Some((number, value)) = r.field()? {
        match (number, value) {
            (2, Value::Bytes(n)) => output = String::from_utf8_lossy(n).into_owned(),
            (4, Value::Bytes(o)) => op = o,
            (5, Value::Bytes(attribute)) => {
                let mut a = Reader::new(attribute);
                let (mut name, mut t) = (&[][..], None);
                while let Some((number, value)) = a.field()? {
                    match (number, value) {
                        (1, Value::Bytes(n)) => name = n,
                        (5, Value::Bytes(b)) => t = Some(b),
                        _ => {}
                    }
                }
                if name == b"value" {
                    found = t;
                }
            }
            _ => {}
        }
    }
    if op != b"Constant" {
        return Ok(None);
    }
    Ok(match found {
        Some(t) => tensor(t)?.map(|(_, init)| (output, init)),
        None => None,
    })
}

fn stored(file: &[u8], constants: bool) -> Result<HashMap<String, Initializer>> {
    const GRAPH: u64 = 7;
    const NODE: u64 = 1;
    const INITIALIZER: u64 = 5;
    let mut out = HashMap::new();
    let mut model = Reader::new(file);
    while let Some((number, value)) = model.field()? {
        let (GRAPH, Value::Bytes(graph)) = (number, value) else {
            continue;
        };
        let mut g = Reader::new(graph);
        while let Some((number, value)) = g.field()? {
            let found = match (number, value) {
                (INITIALIZER, Value::Bytes(t)) => tensor(t)?,
                (NODE, Value::Bytes(n)) if constants => constant(n)?,
                _ => None,
            };
            if let Some((name, init)) = found {
                out.insert(name, init);
            }
        }
    }
    Ok(out)
}

/// The float tensors stored in an ONNX model, by name.
pub fn initializers(file: &[u8]) -> Result<HashMap<String, Initializer>> {
    stored(file, false)
}

/// The initializers and, under the name of each node's output, the float
/// tensors of the graph's `Constant` nodes.
pub fn tensors(file: &[u8]) -> Result<HashMap<String, Initializer>> {
    stored(file, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    fn bytes_field(number: u64, body: &[u8], out: &mut Vec<u8>) {
        varint(number << 3 | 2, out);
        varint(body.len() as u64, out);
        out.extend_from_slice(body);
    }

    fn tensor_proto(
        name: &str,
        dims: &[u64],
        values: &[f32],
        raw: bool,
        data_type: u64,
    ) -> Vec<u8> {
        let mut t = vec![];
        for &d in dims {
            varint(1 << 3, &mut t);
            varint(d, &mut t);
        }
        varint(2 << 3, &mut t);
        varint(data_type, &mut t);
        let packed: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes_field(if raw { 9 } else { 4 }, &packed, &mut t);
        bytes_field(8, name.as_bytes(), &mut t);
        t
    }

    #[test]
    fn float_tensors_are_read_by_name_in_both_encodings() {
        let mut graph = vec![];
        bytes_field(
            5,
            &tensor_proto("w", &[2, 3], &[1., 2., 3., 4., 5., 6.], true, 1),
            &mut graph,
        );
        bytes_field(
            5,
            &tensor_proto("b", &[300], &vec![0.5; 300], false, 1),
            &mut graph,
        );
        // an integer tensor (type 7) is not a weight
        bytes_field(5, &tensor_proto("axes", &[1], &[0.0], true, 7), &mut graph);
        let mut model = vec![];
        varint(1 << 3, &mut model); // ir_version
        varint(6, &mut model);
        bytes_field(7, &graph, &mut model);

        let found = initializers(&model).unwrap();

        assert_eq!(found.len(), 2);
        assert_eq!(found["w"].dims, vec![2, 3]);
        assert_eq!(found["w"].data, vec![1., 2., 3., 4., 5., 6.]);
        assert_eq!(found["b"].data.len(), 300);
    }

    #[test]
    fn the_tensor_of_a_constant_node_is_read_under_its_output_name() {
        let mut attribute = vec![];
        bytes_field(1, b"value", &mut attribute);
        bytes_field(
            5,
            &tensor_proto("", &[2], &[7., 8.], true, 1),
            &mut attribute,
        );
        let mut node = vec![];
        bytes_field(2, b"/gru/Constant_output_0", &mut node);
        bytes_field(4, b"Constant", &mut node);
        bytes_field(5, &attribute, &mut node);
        // a node of another kind with a tensor attribute is not a weight
        let mut other = vec![];
        bytes_field(2, b"shape", &mut other);
        bytes_field(4, b"ConstantOfShape", &mut other);
        bytes_field(5, &attribute, &mut other);
        let mut graph = vec![];
        bytes_field(1, &node, &mut graph);
        bytes_field(1, &other, &mut graph);
        bytes_field(5, &tensor_proto("w", &[1], &[1.], true, 1), &mut graph);
        let mut model = vec![];
        bytes_field(7, &graph, &mut model);

        let found = tensors(&model).unwrap();

        assert_eq!(found.len(), 2);
        assert_eq!(found["/gru/Constant_output_0"].data, vec![7., 8.]);
        assert_eq!(initializers(&model).unwrap().len(), 1);
    }

    #[test]
    fn a_damaged_file_is_an_error_not_a_panic() {
        let mut graph = vec![];
        bytes_field(
            5,
            &tensor_proto("w", &[2, 3], &[1., 2.], true, 1),
            &mut graph,
        );
        let mut model = vec![];
        bytes_field(7, &graph, &mut model);
        assert!(initializers(&model).is_err());
        // cut off in the middle of a field
        assert!(initializers(&model[..model.len() - 3]).is_err());
    }
}
