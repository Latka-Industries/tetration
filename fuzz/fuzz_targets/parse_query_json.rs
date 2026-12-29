//! Fuzz target for closed query wire parse (`parse_query_json`) — THI-604 / THI-607 / THI-918.
//!
//! Mutated inputs must never panic; invalid JSON / unknown keys are expected
//! [`TetError::Validation`] failures. Every accepted query must serialize and parse back to
//! the same document.
//!
//! ```bash
//! cargo +nightly fuzz run parse_query_json
//! ```

#![no_main]

use libfuzzer_sys::fuzz_target;
use tetration::query::parse_query_json;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    // Cap input size so the harness stays responsive under libFuzzer.
    if text.len() > 64 * 1024 {
        return;
    }
    let Ok(doc) = parse_query_json(text) else {
        return;
    };
    let json = serde_json::to_string(&doc).expect("accepted query must serialize");
    let again = parse_query_json(&json)
        .unwrap_or_else(|e| panic!("serialized query {json} does not parse: {e}"));
    // `QueryDocument` has no `PartialEq`; `Debug` covers every field, unlike comparing
    // serialized forms, which would hide a field the serializer always drops.
    assert_eq!(
        format!("{doc:?}"),
        format!("{again:?}"),
        "round trip via {json}"
    );
});
