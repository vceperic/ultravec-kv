//! Dependency-free IEEE-754 binary16 and bfloat16 conversions used by the normative
//! serializers (fp16 scales, norms and gains; bf16 rows).

pub fn from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;

    if exponent == 0xff {
        return if mantissa == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00
        };
    }

    let half_exp = exponent - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let significand = mantissa | 0x80_0000;
        let shift = (14 - half_exp) as u32;
        let mut half_mant = (significand >> shift) as u16;
        let remainder = significand & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && half_mant & 1 != 0) {
            half_mant = half_mant.wrapping_add(1);
        }
        return sign | half_mant;
    }

    let mut half_exp_bits = (half_exp as u16) << 10;
    let mut half_mant = (mantissa >> 13) as u16;
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && half_mant & 1 != 0) {
        half_mant += 1;
        if half_mant == 0x400 {
            half_mant = 0;
            half_exp_bits += 0x400;
            if half_exp_bits >= 0x7c00 {
                return sign | 0x7c00;
            }
        }
    }
    sign | half_exp_bits | half_mant
}

pub fn to_f32(value: u16) -> f32 {
    let sign = ((value & 0x8000) as u32) << 16;
    let exponent = ((value >> 10) & 0x1f) as u32;
    let mantissa = (value & 0x03ff) as u32;
    let bits = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut mant = mantissa;
            let mut exp = -14i32;
            while mant & 0x400 == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3ff;
            sign | (((exp + 127) as u32) << 23) | (mant << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}

pub fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

pub fn from_bf16(value: u16) -> f32 {
    f32::from_bits((value as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        assert_eq!(from_f32(0.0), 0x0000);
        assert_eq!(from_f32(-0.0), 0x8000);
        assert_eq!(from_f32(1.0), 0x3c00);
        assert_eq!(from_f32(-2.0), 0xc000);
        assert_eq!(to_f32(0x3c00), 1.0);
        assert_eq!(to_f32(0xc000), -2.0);
    }

    #[test]
    fn finite_round_trip_is_close() {
        for value in [-100.0f32, -0.3, 0.001, 0.3, 12.75, 65504.0] {
            let got = to_f32(from_f32(value));
            assert!((got - value).abs() <= value.abs().max(1.0) * 0.001);
        }
    }

    #[test]
    fn bf16_round_trip_is_close() {
        for value in [-100.0f32, -0.3, 0.001, 0.3, 12.75, 65504.0] {
            let got = from_bf16(to_bf16(value));
            assert!((got - value).abs() <= value.abs().max(1.0) * 0.005);
        }
    }
}
