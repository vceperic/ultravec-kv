//! Bit-exact packing shared by CPU references and GPU contract tests.

pub fn packed_bytes(items: usize, bits: u8) -> usize {
    (items * bits as usize).div_ceil(8)
}

/// Pack fixed-width unsigned values most-significant-bit first.
pub fn pack(values: &[u16], bits: u8) -> Result<Vec<u8>, String> {
    if !(1..=16).contains(&bits) {
        return Err(format!("bits must be in 1..=16, got {bits}"));
    }
    let max = if bits == 16 {
        u16::MAX
    } else {
        (1u16 << bits) - 1
    };
    if let Some(value) = values.iter().find(|value| **value > max) {
        return Err(format!("value {value} does not fit in {bits} bits"));
    }
    let mut out = Vec::with_capacity(packed_bytes(values.len(), bits));
    let mut buffer = 0u32;
    let mut buffered = 0u32;
    for value in values {
        buffer = (buffer << bits) | *value as u32;
        buffered += bits as u32;
        while buffered >= 8 {
            buffered -= 8;
            out.push(((buffer >> buffered) & 0xff) as u8);
        }
    }
    if buffered > 0 {
        out.push(((buffer << (8 - buffered)) & 0xff) as u8);
    }
    Ok(out)
}

pub fn unpack(data: &[u8], count: usize, bits: u8) -> Result<Vec<u16>, String> {
    if !(1..=16).contains(&bits) {
        return Err(format!("bits must be in 1..=16, got {bits}"));
    }
    let expected = packed_bytes(count, bits);
    if data.len() != expected {
        return Err(format!(
            "packed buffer has {} bytes, expected {expected}",
            data.len()
        ));
    }
    let mask = if bits == 16 {
        u32::from(u16::MAX)
    } else {
        (1u32 << bits) - 1
    };
    let mut out = Vec::with_capacity(count);
    let mut buffer = 0u32;
    let mut buffered = 0u32;
    let mut offset = 0usize;
    while out.len() < count {
        while buffered < bits as u32 {
            buffer = (buffer << 8) | data[offset] as u32;
            offset += 1;
            buffered += 8;
        }
        buffered -= bits as u32;
        out.push(((buffer >> buffered) & mask) as u16);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_unaligned_widths() {
        for bits in 1..=12 {
            let mask = (1u16 << bits) - 1;
            let values: Vec<u16> = (0..37).map(|i| (i * 29) as u16 & mask).collect();
            let packed = pack(&values, bits).unwrap();
            assert_eq!(packed.len(), packed_bytes(values.len(), bits));
            assert_eq!(unpack(&packed, values.len(), bits).unwrap(), values);
        }
    }

    #[test]
    fn rejects_wrong_length() {
        assert!(unpack(&[0], 9, 1).is_err());
    }
}
