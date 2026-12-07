use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::error::{Result, RvcsError};
use crate::json_util::StrictJson;

pub type Rat = BigRational;

pub trait ToBigInt {
    fn to_bigint(self) -> BigInt;
}

impl ToBigInt for BigInt {
    fn to_bigint(self) -> BigInt {
        self
    }
}

impl ToBigInt for &BigInt {
    fn to_bigint(self) -> BigInt {
        self.clone()
    }
}

macro_rules! impl_to_bigint {
    ($($t:ty),*) => {
        $(
            impl ToBigInt for $t {
                fn to_bigint(self) -> BigInt {
                    BigInt::from(self)
                }
            }
        )*
    };
}

impl_to_bigint!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, isize, usize);

pub fn rat_int(n: impl ToBigInt) -> Rat {
    Rat::from_integer(n.to_bigint())
}

pub fn rat_frac(numer: impl ToBigInt, denom: impl ToBigInt) -> Rat {
    Rat::new(numer.to_bigint(), denom.to_bigint())
}

pub fn rat_str(r: &Rat) -> String {
    if r.denom().is_one() {
        r.numer().to_string()
    } else {
        format!("{}/{}", r.numer(), r.denom())
    }
}

/// Parse exact rational numbers matching Python's `fractions.Fraction(str)`:
/// signed integers (`"0"`, `"-3"`), ratios (`"1/2"`, `"-3/4"`), decimals (`"0.05"`, `".5"`, `"1."`),
/// and scientific notation (`"1e-3"`, `"-2.5E2"`).
pub fn parse_fraction(input: &str) -> Result<Rat> {
    let s = input.trim();
    if s.is_empty() {
        return Err(RvcsError::msg(format!("invalid rational {input:?}")));
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    if rest.is_empty() {
        return Err(RvcsError::msg(format!("invalid rational {input:?}")));
    }

    let apply_sign = |r: Rat| if neg { -r } else { r };

    if let Some((num_s, den_s)) = rest.split_once('/') {
        if num_s.is_empty()
            || den_s.is_empty()
            || !num_s.bytes().all(|b| b.is_ascii_digit())
            || !den_s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(RvcsError::msg(format!("invalid rational {input:?}")));
        }
        let num: BigInt = num_s
            .parse()
            .map_err(|_| RvcsError::msg(format!("invalid rational {input:?}")))?;
        let den: BigInt = den_s
            .parse()
            .map_err(|_| RvcsError::msg(format!("invalid rational {input:?}")))?;
        if den.is_zero() {
            return Err(RvcsError::msg(format!("zero denominator in {input:?}")));
        }
        return Ok(apply_sign(Rat::new(num, den)));
    }

    let (mantissa, exp_opt) = if let Some(idx) = rest.find(['e', 'E']) {
        (&rest[..idx], Some(&rest[idx + 1..]))
    } else {
        (rest, None)
    };

    let (int_part, frac_part) = if let Some((i, f)) = mantissa.split_once('.') {
        (i, f)
    } else {
        (mantissa, "")
    };

    if (int_part.is_empty() && frac_part.is_empty())
        || !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(RvcsError::msg(format!("invalid rational {input:?}")));
    }

    let exp: i64 = if let Some(exp_s) = exp_opt {
        let exp_digits = exp_s.strip_prefix(['+', '-']).unwrap_or(exp_s);
        if exp_digits.is_empty() || !exp_digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(RvcsError::msg(format!("invalid rational {input:?}")));
        }
        exp_s
            .parse()
            .map_err(|_| RvcsError::msg(format!("invalid rational {input:?}")))?
    } else {
        0
    };

    let combined = format!("{int_part}{frac_part}");
    let numer: BigInt = combined
        .parse()
        .map_err(|_| RvcsError::msg(format!("invalid rational {input:?}")))?;
    if numer.is_zero() {
        return Ok(Rat::zero());
    }
    let shift = exp
        .checked_sub(frac_part.len() as i64)
        .ok_or_else(|| RvcsError::msg(format!("exponent overflow in {input:?}")))?;
    let ten = BigInt::from(10u8);
    let value = if shift >= 0 {
        let pow = ten.pow(u32::try_from(shift).map_err(|_| RvcsError::msg("exponent too large"))?);
        Rat::from_integer(numer * pow)
    } else {
        let pow =
            ten.pow(u32::try_from(-shift).map_err(|_| RvcsError::msg("exponent too small"))?);
        Rat::new(numer, pow)
    };
    Ok(apply_sign(value))
}

pub fn rate_from_json(value: Option<&StrictJson>, default_str: &str, name: &str) -> Result<Rat> {
    let parsed = match value {
        None => parse_fraction(default_str),
        Some(StrictJson::Str(s)) => parse_fraction(s),
        Some(StrictJson::Int(n)) => Ok(Rat::from_integer(n.clone())),
        Some(StrictJson::Decimal(s)) => parse_fraction(s),
        Some(_) => Err(RvcsError::msg(format!("invalid {name}"))),
    }
    .map_err(|_| RvcsError::msg(format!("invalid {name}")))?;

    if !(parsed.is_positive() && parsed < Rat::one()) {
        return Err(RvcsError::msg(format!(
            "{name} must be strictly between 0 and 1"
        )));
    }
    Ok(parsed)
}
