//! Parse reduction / parametric operation keys from the flat wire.

use serde_json::{Map, Value};

use super::super::document::QueryLimits;
use super::super::types::{Operation, TetError, TransformMethod};

pub(super) fn parse_operation(name: &str, v: &Value) -> Result<Operation, TetError> {
    match name {
        "quantile" => {
            let (axes, obj) = parse_parametric_op_object("quantile", v, &["q"])?;
            let q = required_option("quantile", obj, "q")?;
            let q = parse_number_option("quantile", "q", q)?;
            Ok(Operation::Quantile { axes, q })
        }
        "histogram" => {
            let (axes, obj) = parse_parametric_op_object("histogram", v, &["bins", "min", "max"])?;
            let bins = required_option("histogram", obj, "bins")?
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| {
                    TetError::Validation("`histogram.bins` must be a non-negative integer".into())
                })?;
            let min = optional_number_option("histogram", obj, "min")?;
            let max = optional_number_option("histogram", obj, "max")?;
            Ok(Operation::Histogram {
                axes,
                bins,
                min,
                max,
            })
        }
        "null_count" => {
            if v.is_object() {
                let (axes, obj) = parse_parametric_op_object("null_count", v, &["fill"])?;
                let fill = optional_number_option("null_count", obj, "fill")?;
                Ok(Operation::NullCount { axes, fill })
            } else {
                let axes = parse_axis_spec(v)?;
                Ok(Operation::NullCount { axes, fill: None })
            }
        }
        "transform" => {
            let (axes, obj) = parse_parametric_op_object("transform", v, &["method"])?;
            let method = required_option("transform", obj, "method")?
                .as_str()
                .ok_or_else(|| {
                    TetError::Validation("`transform.method` must be a string".into())
                })?;
            let method = TransformMethod::parse(method)?;
            Ok(Operation::Transform { method, axes })
        }
        other => {
            let axes = if let Value::Object(obj) = v {
                reject_unknown_options(other, obj, &[])?;
                parse_axis_option(other, obj)?.ok_or_else(|| {
                    TetError::Validation("axis object must include `axis` or `axes`".into())
                })?
            } else {
                parse_axis_spec(v)?
            };
            Operation::from_axes_key(other, axes).ok_or_else(|| {
                TetError::Validation(format!(
                    "internal: op key `{other}` is listed but not axes-only"
                ))
            })
        }
    }
}

fn parse_parametric_op_object<'a>(
    op: &str,
    v: &'a Value,
    options: &[&str],
) -> Result<(Vec<String>, &'a Map<String, Value>), TetError> {
    let obj = v.as_object().ok_or_else(|| {
        TetError::Validation(format!(
            "`{op}` must be a JSON object (e.g. {{ \"q\": 0.95, \"axis\": 0 }})"
        ))
    })?;
    reject_unknown_options(op, obj, options)?;
    let axes = parse_axis_option(op, obj)?.unwrap_or_default();
    Ok((axes, obj))
}

/// Accept only `options` plus the shared `axis` / `axes` keys.
fn reject_unknown_options(
    op: &str,
    obj: &Map<String, Value>,
    options: &[&str],
) -> Result<(), TetError> {
    for key in obj.keys() {
        if !matches!(key.as_str(), "axis" | "axes") && !options.contains(&key.as_str()) {
            let expected: Vec<&str> = options.iter().copied().chain(["axis", "axes"]).collect();
            return Err(TetError::Validation(format!(
                "unknown field `{op}.{key}` (expected {})",
                expected.join(", ")
            )));
        }
    }
    Ok(())
}

fn parse_axis_option(op: &str, obj: &Map<String, Value>) -> Result<Option<Vec<String>>, TetError> {
    match (obj.get("axis"), obj.get("axes")) {
        (Some(_), Some(_)) => Err(TetError::Validation(format!(
            "use either `{op}.axis` or `{op}.axes`, not both"
        ))),
        (Some(spec), None) | (None, Some(spec)) => parse_axis_spec(spec).map(Some),
        (None, None) => Ok(None),
    }
}

fn required_option<'a>(
    op: &str,
    obj: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Value, TetError> {
    obj.get(key)
        .ok_or_else(|| TetError::Validation(format!("`{op}.{key}` is required")))
}

fn optional_number_option(
    op: &str,
    obj: &Map<String, Value>,
    key: &str,
) -> Result<Option<f64>, TetError> {
    obj.get(key)
        .map(|v| parse_number_option(op, key, v))
        .transpose()
}

fn parse_number_option(op: &str, key: &str, v: &Value) -> Result<f64, TetError> {
    v.as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| TetError::Validation(format!("`{op}.{key}` must be a finite number")))
}

fn parse_axis_spec(v: &Value) -> Result<Vec<String>, TetError> {
    match v {
        Value::Null => Err(TetError::Validation("axis spec must not be null".into())),
        Value::Number(n) => {
            let idx = parse_axis_index_number(n)?;
            Ok(vec![idx])
        }
        Value::String(s) => Ok(vec![validate_axis_token(s)?]),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(parse_axis_spec_item(item)?);
            }
            Ok(out)
        }
        Value::Object(_) | Value::Bool(_) => Err(TetError::Validation(
            "axis spec must be a number, string, or array".into(),
        )),
    }
}

pub(super) fn parse_axis_spec_item(v: &Value) -> Result<String, TetError> {
    match v {
        Value::Number(n) => parse_axis_index_number(n),
        Value::String(s) => validate_axis_token(s),
        _ => Err(TetError::Validation(
            "axis list entries must be numbers or strings".into(),
        )),
    }
}

fn parse_axis_index_number(n: &serde_json::Number) -> Result<String, TetError> {
    let u = n
        .as_u64()
        .ok_or_else(|| TetError::Validation("axis index must be a non-negative integer".into()))?;
    Ok(u.to_string())
}

fn validate_axis_token(s: &str) -> Result<String, TetError> {
    if s.is_empty() {
        return Err(TetError::Validation("axis index must not be empty".into()));
    }
    if s.len() > QueryLimits::DEFAULT.max_operation_axis_label_len {
        return Err(TetError::Validation(format!(
            "axis label exceeds maximum length ({})",
            QueryLimits::DEFAULT.max_operation_axis_label_len
        )));
    }
    super::super::resolve_axes::validate_axis_label_token(s)?;
    Ok(s.to_owned())
}
