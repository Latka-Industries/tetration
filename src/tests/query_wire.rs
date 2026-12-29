//! Query wire round trips and strict operation options.

use crate::query::{Operation, QueryDocument, parse_query_json, validate_query};

/// Serialize `doc`, parse it again, and require the same document.
fn assert_round_trip(doc: &QueryDocument, context: &str) -> serde_json::Value {
    let text = serde_json::to_string(doc).unwrap_or_else(|e| panic!("{context}: {e}"));
    let again = parse_query_json(&text).unwrap_or_else(|e| panic!("{context} -> {text}: {e}"));
    assert_eq!(
        format!("{doc:?}"),
        format!("{again:?}"),
        "{context} -> {text}"
    );
    serde_json::from_str(&text).unwrap()
}

fn round_trip(json: &str) -> serde_json::Value {
    let doc = parse_query_json(json).unwrap_or_else(|e| panic!("{json}: {e}"));
    validate_query(&doc).unwrap_or_else(|e| panic!("{json}: {e}"));
    assert_round_trip(&doc, json)
}

#[test]
fn named_axes_round_trip() {
    let out = round_trip(r#"{"dataset":"a","sum":"time"}"#);
    assert_eq!(out["sum"], "time");
    let out = round_trip(r#"{"dataset":"a","sum":["time","lat"]}"#);
    assert_eq!(out["sum"], serde_json::json!(["time", "lat"]));
    let out = round_trip(r#"{"dataset":"a","sum":["time",1]}"#);
    assert_eq!(out["sum"], serde_json::json!(["time", 1]));
    let out = round_trip(r#"{"dataset":"a","quantile":{"q":0.5,"axes":["time","lat"]}}"#);
    assert_eq!(out["quantile"]["axes"], serde_json::json!(["time", "lat"]));
    round_trip(r#"{"dataset":"a","pipeline":[{"sum":"time"}]}"#);
}

#[test]
fn numeric_axes_keep_their_wire_shape() {
    assert_eq!(round_trip(r#"{"dataset":"a","sum":["0"]}"#)["sum"], 0);
    assert_eq!(
        round_trip(r#"{"dataset":"a","sum":["0","1"]}"#)["sum"],
        serde_json::json!([0, 1])
    );
    // Leading zeros survive so the parsed token is unchanged.
    round_trip(r#"{"dataset":"a","sum":"01","group_by":{"by":"labels","axes":["02"]}}"#);
    round_trip(r#"{"dataset":"a","sum":["00","1"]}"#);
    round_trip(r#"{"dataset":"a","quantile":{"q":0.5,"axis":"01"}}"#);
    round_trip(r#"{"dataset":"a","window":{"axis":"01","size":2,"mode":"bins"},"sum":[]}"#);
    round_trip(r#"{"dataset":"a","align":{"with":"b","axes":["01",2]}}"#);
}

#[test]
fn standalone_pipeline_write_steps_round_trip() {
    for write in [
        r#""switch""#,
        "{}",
        r#""ram""#,
        r#"{"target":"sidecar","path":"out.tet","timestamp":false}"#,
    ] {
        let json = format!(
            r#"{{"dataset":"a","pipeline":[{{"transform":{{"method":"zscore"}}}},{{"write":{write}}}]}}"#
        );
        let out = round_trip(&json);
        assert!(out["pipeline"][1].get("write").is_some(), "{out}");
    }
    // Parsed but invalid: still has to come back unchanged.
    let json = r#"{"dataset":"a","pipeline":[{"write":"switch"}]}"#;
    assert_round_trip(&parse_query_json(json).unwrap(), json);
}

#[test]
fn explicit_defaults_round_trip() {
    round_trip(r#"{"dataset":"a","transform":{"method":"zscore"},"write":"switch"}"#);
    round_trip(r#"{"dataset":"a","execution":{}}"#);
    for bps in 0..=10_000 {
        round_trip(&format!(
            r#"{{"dataset":"a","execution":{{"memory_budget_percent_bps":{bps}}}}}"#
        ));
    }
}

#[test]
fn every_operation_round_trips() {
    for key in Operation::WIRE_KEYS {
        for axes in ["[]", "[0]", "[0,1]", r#"["time"]"#, r#"["time",1]"#] {
            let body = match *key {
                "quantile" => format!(r#"{{"q":0.25,"axes":{axes}}}"#),
                "histogram" => format!(r#"{{"bins":4,"min":-1.5,"max":2,"axes":{axes}}}"#),
                "null_count" => format!(r#"{{"fill":-999,"axes":{axes}}}"#),
                "transform" => format!(r#"{{"method":"zscore","axes":{axes}}}"#),
                _ => axes.to_owned(),
            };
            for json in [
                format!(r#"{{"dataset":"a","{key}":{body}}}"#),
                format!(r#"{{"dataset":"a","pipeline":[{{"{key}":{body}}}]}}"#),
            ] {
                assert_round_trip(&parse_query_json(&json).unwrap(), &json);
            }
        }
    }
}

#[test]
fn float_literals_round_trip_exactly() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..2000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let value = f64::from_bits(state);
        if value.is_finite() {
            let mut doc = parse_query_json(r#"{"dataset":"a"}"#).unwrap();
            doc.operation = Some(Operation::NullCount {
                axes: Vec::new(),
                fill: Some(value),
            });
            assert_round_trip(&doc, "float literal");
        }
    }
}

fn parse_error(json: &str) -> String {
    match parse_query_json(json) {
        Err(crate::query::TetError::Validation(msg)) => msg,
        other => panic!("{json}: expected a validation error, got {other:?}"),
    }
}

#[test]
fn unknown_operation_options_are_rejected() {
    for (op, body) in [
        ("quantile", r#""q":0.5,"axies":[0]"#),
        ("histogram", r#""bins":2,"axies":[0]"#),
        ("null_count", r#""axies":[0]"#),
        ("transform", r#""method":"zscore","axies":[0]"#),
        ("sum", r#""axis":0,"axies":[0]"#),
    ] {
        let expected = format!("unknown field `{op}.axies`");
        let err = parse_error(&format!(r#"{{"dataset":"a","{op}":{{{body}}}}}"#));
        assert!(err.contains(&expected), "{err}");
        let err = parse_error(&format!(
            r#"{{"dataset":"a","pipeline":[{{"{op}":{{{body}}}}}]}}"#
        ));
        assert!(err.contains(&expected), "{err}");
    }
    // Options of one operation are unknown on another.
    parse_error(r#"{"dataset":"a","quantile":{"q":0.5,"bins":2}}"#);
    parse_error(r#"{"dataset":"a","sum":{"axis":0,"q":0.5}}"#);
}

#[test]
fn conflicting_axis_options_are_rejected() {
    for json in [
        r#"{"dataset":"a","quantile":{"q":0.5,"axis":0,"axes":[1]}}"#,
        r#"{"dataset":"a","sum":{"axis":0,"axes":[1]}}"#,
    ] {
        let err = parse_error(json);
        assert!(err.contains("not both"), "{err}");
    }
}

#[test]
fn mistyped_operation_options_are_rejected() {
    for bad in [r#""0""#, "true", "null", "[0]", "{}"] {
        for (op, body, field) in [
            ("quantile", format!(r#""q":{bad}"#), "q"),
            ("histogram", format!(r#""bins":{bad}"#), "bins"),
            (
                "histogram",
                format!(r#""bins":2,"min":{bad},"max":1"#),
                "min",
            ),
            (
                "histogram",
                format!(r#""bins":2,"min":0,"max":{bad}"#),
                "max",
            ),
            ("null_count", format!(r#""fill":{bad}"#), "fill"),
        ] {
            let err = parse_error(&format!(r#"{{"dataset":"a","{op}":{{{body}}}}}"#));
            assert!(err.contains(&format!("`{op}.{field}` must be")), "{err}");
        }
    }
    let err = parse_error(r#"{"dataset":"a","transform":{"method":1}}"#);
    assert!(err.contains("`transform.method` must be"), "{err}");
    let err = parse_error(r#"{"dataset":"a","quantile":{}}"#);
    assert!(err.contains("`quantile.q` is required"), "{err}");
    assert!(
        crate::query::parse_query_toml("dataset = \"a\"\nnull_count = { fill = nan }").is_err()
    );
}

#[test]
fn spill_with_a_reduction_is_rejected() {
    for json in [
        r#"{"dataset":"a","sum":[],"spill":"x.bin"}"#,
        r#"{"dataset":"a","median":0,"spill":"x.bin"}"#,
        r#"{"dataset":"a","group_by":[0],"sum":[],"spill":"x.bin"}"#,
        r#"{"dataset":"a","pipeline":[{"sum":[]},{"spill":"x.bin"}]}"#,
    ] {
        let doc = parse_query_json(json).unwrap();
        match validate_query(&doc) {
            Err(crate::query::TetError::Validation(msg)) => {
                assert!(msg.contains("`spill`"), "{msg}");
            }
            other => panic!("{json}: expected a validation error, got {other:?}"),
        }
    }
    round_trip(r#"{"dataset":"a","pipeline":[{"select":[{}]},{"spill":"x.bin"}]}"#);
}

/// Round-trip every accepted query file in `dir`; returns (accepted, rejected).
fn round_trip_dir(dir: &str) -> (usize, usize) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
    let (mut accepted, mut rejected) = (0, 0);
    for entry in std::fs::read_dir(&root).unwrap_or_else(|e| panic!("{dir}: {e}")) {
        let path = entry.unwrap().path();
        let parse = match path.extension().and_then(|e| e.to_str()) {
            Some("json") => parse_query_json,
            Some("toml") => crate::query::parse_query_toml,
            _ => continue,
        };
        let text = std::fs::read_to_string(&path).unwrap();
        match parse(&text) {
            Ok(doc) => {
                assert_round_trip(&doc, &path.display().to_string());
                accepted += 1;
            }
            Err(_) => rejected += 1,
        }
    }
    (accepted, rejected)
}

#[test]
fn fixtures_and_fuzz_corpus_round_trip() {
    for dir in ["fixtures/queries", "conformance/accept/queries"] {
        let (accepted, rejected) = round_trip_dir(dir);
        assert!(
            accepted > 0 && rejected == 0,
            "{dir}: {accepted} / {rejected}"
        );
    }
    round_trip_dir("conformance/reject/queries");
    let (accepted, _) = round_trip_dir("fuzz/corpus/parse_query_json");
    assert!(accepted > 0);
}
