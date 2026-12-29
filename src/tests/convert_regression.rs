//! Regression tests for import bugs that silently changed values or metadata.

use std::path::Path;

use serde_json::{Value, json};

use crate::catalog::{CHUNK_PAYLOAD_CODEC_V1, DATASET_DTYPE_TAG_V1, read_tet_summary_v1};
use crate::convert::{ConvertError, ConvertOptions, convert_to_tet, convert_to_tet_with_options};

/// Wire dtype and decoded bytes of a dataset whose chunks are laid out in row-major order.
fn dataset_bytes(path: &Path, name: &str) -> (u32, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap();
    let summary = read_tet_summary_v1(&bytes).unwrap();
    let id = summary
        .datasets
        .iter()
        .position(|d| d.name == name)
        .unwrap_or_else(|| panic!("missing dataset {name}"));
    let mut out = Vec::new();
    for chunk in summary.chunks.iter().filter(|c| c.dataset_id == id as u64) {
        let start = usize::try_from(chunk.payload_offset).unwrap();
        let end = start + usize::try_from(chunk.stored_byte_len).unwrap();
        let raw = CHUNK_PAYLOAD_CODEC_V1
            .decode_tile_payload(
                &bytes[start..end],
                chunk.raw_byte_len,
                chunk.stored_byte_len,
                chunk.codec,
            )
            .unwrap();
        out.extend_from_slice(&raw);
    }
    (summary.datasets[id].dtype, out)
}

fn i32_le(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn i32_be(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn zarr_group(root: &Path) {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(
        root.join("zarr.json"),
        r#"{"zarr_format":3,"node_type":"group"}"#,
    )
    .unwrap();
}

/// Write one 1-D Zarr v3 array. `codecs: None` omits the field.
fn zarr_array(
    root: &Path,
    name: &str,
    data_type: &str,
    len: usize,
    chunk: usize,
    codecs: Option<Value>,
    chunks: &[Vec<u8>],
) {
    let dir = root.join(name);
    std::fs::create_dir_all(dir.join("c")).unwrap();
    let mut meta = json!({
        "zarr_format": 3,
        "node_type": "array",
        "shape": [len],
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [chunk]}},
    });
    if let Some(codecs) = codecs {
        meta["codecs"] = codecs;
    }
    std::fs::write(dir.join("zarr.json"), meta.to_string()).unwrap();
    for (i, bytes) in chunks.iter().enumerate() {
        std::fs::write(dir.join("c").join(i.to_string()), bytes).unwrap();
    }
}

fn zstd_bytes(raw: &[u8]) -> Vec<u8> {
    zstd::encode_all(raw, 1).unwrap()
}

#[test]
fn zarr_v3_big_endian_bytes_are_swapped() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store.zarr");
    zarr_group(&store);
    let big = json!({"name": "bytes", "configuration": {"endian": "big"}});
    let values = [1, -2, 300_000, 4];
    let raw = i32_be(&values);
    let want = i32_le(&values);

    zarr_array(
        &store,
        "raw",
        "int32",
        4,
        2,
        Some(json!([big])),
        &[raw[..8].to_vec(), raw[8..].to_vec()],
    );
    zarr_array(
        &store,
        "packed",
        "int32",
        4,
        4,
        Some(json!([big, {"name": "zstd", "configuration": {"level": 1}}])),
        &[zstd_bytes(&raw)],
    );
    zarr_array(
        &store,
        "wide",
        "float64",
        1,
        1,
        Some(json!([big])),
        &[1.25f64.to_be_bytes().to_vec()],
    );
    zarr_array(
        &store,
        "short",
        "int16",
        1,
        1,
        Some(json!([big])),
        &[(-300i16).to_be_bytes().to_vec()],
    );
    zarr_array(
        &store,
        "byte",
        "uint8",
        2,
        2,
        Some(json!([big])),
        &[vec![7, 9]],
    );

    // `--chunk-mib` merges the two `raw` chunks through the rechunking path.
    for (file, chunk_mib) in [("plain.tet", None), ("retiled.tet", Some(1))] {
        let out = dir.path().join(file);
        let options = ConvertOptions {
            parallel_jobs: 1,
            strict: true,
            chunk_mib,
        };
        convert_to_tet_with_options(&store, &out, options, None::<fn(_)>).unwrap();
        assert_eq!(dataset_bytes(&out, "raw").1, want);
        assert_eq!(dataset_bytes(&out, "packed").1, want);
        assert_eq!(dataset_bytes(&out, "wide").1, 1.25f64.to_le_bytes());
        assert_eq!(dataset_bytes(&out, "short").1, (-300i16).to_le_bytes());
        assert_eq!(
            dataset_bytes(&out, "byte"),
            (DATASET_DTYPE_TAG_V1.u8, vec![7, 9])
        );
    }
}

#[test]
fn zarr_v3_little_endian_chains_still_import() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store.zarr");
    zarr_group(&store);
    let raw = i32_le(&[5, 6]);
    let little = json!({"name": "bytes", "configuration": {"endian": "little"}});
    let zstd = json!({"name": "zstd", "configuration": {"level": 1, "checksum": false}});
    let cases = [
        ("little", Some(json!([little])), raw.clone()),
        ("no_config", Some(json!([{"name": "bytes"}])), raw.clone()),
        ("shorthand", Some(json!(["bytes"])), raw.clone()),
        ("no_codecs", None, raw.clone()),
        ("zstd", Some(json!([little, zstd])), zstd_bytes(&raw)),
    ];
    for (name, codecs, chunk) in &cases {
        zarr_array(
            &store,
            name,
            "int32",
            2,
            2,
            codecs.clone(),
            std::slice::from_ref(chunk),
        );
    }
    let out = dir.path().join("out.tet");
    let report = convert_to_tet(&store, &out).unwrap();
    assert!(report.skipped.is_empty(), "{:?}", report.skipped);
    for (name, _, _) in &cases {
        assert_eq!(dataset_bytes(&out, name).1, raw, "{name}");
    }
}

#[test]
fn zarr_v3_unhandled_codec_chains_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let store = dir.path().join("store.zarr");
    zarr_group(&store);
    let raw = i32_le(&[5, 6]);
    let bytes = json!({"name": "bytes", "configuration": {"endian": "little"}});
    let zstd = json!({"name": "zstd"});
    zarr_array(
        &store,
        "good",
        "int32",
        2,
        2,
        Some(json!([bytes])),
        std::slice::from_ref(&raw),
    );
    let cases = [
        (
            "transposed",
            json!([{"name": "transpose", "configuration": {"order": [0]}}, bytes]),
            "transpose",
        ),
        ("checksum", json!([bytes, {"name": "crc32c"}]), "crc32c"),
        ("gzip", json!([bytes, {"name": "gzip"}]), "gzip"),
        ("reversed", json!([zstd, bytes]), "out of order"),
        ("twice", json!([bytes, zstd, zstd]), "zstd"),
        (
            "odd_endian",
            json!([{"name": "bytes", "configuration": {"endian": "middle"}}]),
            "middle",
        ),
        ("nameless", json!([{}]), "codec"),
    ];
    for (name, codecs, _) in &cases {
        zarr_array(
            &store,
            name,
            "int32",
            2,
            2,
            Some(codecs.clone()),
            std::slice::from_ref(&raw),
        );
    }

    let out = dir.path().join("out.tet");
    let report = convert_to_tet(&store, &out).unwrap();
    assert_eq!(report.dataset_names, vec!["good".to_owned()]);
    assert_eq!(report.skipped.len(), cases.len());
    for (name, _, needle) in &cases {
        let skip = report.skipped.iter().find(|s| s.path == *name).unwrap();
        assert!(skip.reason.contains(needle), "{name}: {}", skip.reason);
    }

    let strict_out = dir.path().join("strict.tet");
    let options = ConvertOptions {
        parallel_jobs: 1,
        strict: true,
        chunk_mib: None,
    };
    let err = convert_to_tet_with_options(&store, &strict_out, options, None::<fn(_)>).unwrap_err();
    assert!(matches!(err, ConvertError::StrictSkips { .. }), "{err}");
    assert!(!strict_out.exists());
}

#[cfg(any(feature = "tetration-hdf5", feature = "tetration-netcdf"))]
const I8_VALUES: [i8; 4] = [-128, -5, 3, 127];

#[cfg(any(feature = "tetration-hdf5", feature = "tetration-netcdf"))]
fn assert_i8_widened(path: &Path) {
    let want: Vec<u8> = I8_VALUES
        .iter()
        .flat_map(|&v| i16::from(v).to_le_bytes())
        .collect();
    for name in ["flat", "cube"] {
        assert_eq!(
            dataset_bytes(path, name),
            (DATASET_DTYPE_TAG_V1.i16, want.clone()),
            "{name}"
        );
    }
    assert_eq!(
        dataset_bytes(path, "unsigned"),
        (DATASET_DTYPE_TAG_V1.u8, vec![0, 200, 3, 255])
    );
    let summary = read_tet_summary_v1(&std::fs::read(path).unwrap()).unwrap();
    let coords = summary.metadata.datasets["flat"].coords.as_ref().unwrap();
    assert_eq!(coords["flat"].labels, ["-128", "-5", "3", "127"]);
}

#[cfg(feature = "tetration-hdf5")]
fn h5_attr<T: hdf5_metno::H5Type>(ds: &hdf5_metno::Dataset, name: &str, value: T) {
    let attr = ds.new_attr::<T>().create(name).unwrap();
    attr.write_scalar(&value).unwrap();
}

#[cfg(feature = "tetration-hdf5")]
#[test]
fn hdf5_int8_is_widened_to_i16() {
    super::ensure_hdf5_no_file_locking();
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.h5");
    {
        let file = hdf5_metno::File::create(&src).unwrap();
        let flat = file
            .new_dataset_builder()
            .with_data(&I8_VALUES)
            .create("flat")
            .unwrap();
        let coords: hdf5_metno::types::VarLenUnicode = "flat".parse().unwrap();
        h5_attr(&flat, "coordinates", coords);
        let cube = file
            .new_dataset::<i8>()
            .shape([2, 1, 2])
            .chunk([1, 1, 2])
            .create("cube")
            .unwrap();
        cube.write_raw(&I8_VALUES).unwrap();
        file.new_dataset_builder()
            .with_data(&[0u8, 200, 3, 255])
            .create("unsigned")
            .unwrap();
    }
    let out = dir.path().join("out.tet");
    convert_to_tet(&src, &out).unwrap();
    assert_i8_widened(&out);
}

#[cfg(feature = "tetration-netcdf")]
#[test]
fn netcdf_int8_is_widened_to_i16() {
    super::ensure_hdf5_no_file_locking();
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.nc");
    let mut file = netcdf::create(&src).unwrap();
    file.add_dimension("x", 4).unwrap();
    file.add_dimension("y", 2).unwrap();
    let mut flat = file.add_variable::<i8>("flat", &["x"]).unwrap();
    flat.put_values(&I8_VALUES, ..).unwrap();
    let mut cube = file.add_variable::<i8>("cube", &["y", "y"]).unwrap();
    cube.set_chunking(&[1, 2]).unwrap();
    cube.put_values(&I8_VALUES, ..).unwrap();
    let mut unsigned = file.add_variable::<u8>("unsigned", &["x"]).unwrap();
    unsigned.put_values(&[0u8, 200, 3, 255], ..).unwrap();
    file.close().unwrap();

    let out = dir.path().join("out.tet");
    convert_to_tet(&src, &out).unwrap();
    assert_i8_widened(&out);
}

#[cfg(feature = "tetration-parquet")]
#[test]
fn parquet_64_bit_integers_after_null_convert_to_f64() {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch, UInt64Array};

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("in.parquet");
    let big = 1u64 << 63;
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "signed",
            Arc::new(Int64Array::from(vec![Some(1), None, Some(2), Some(-7)])),
        ),
        (
            "unsigned",
            Arc::new(UInt64Array::from(vec![None, Some(2), None, Some(big)])),
        ),
        (
            "narrow",
            Arc::new(Int32Array::from(vec![Some(1), None, Some(-2), Some(3)])),
        ),
        (
            "float",
            Arc::new(Float64Array::from(vec![
                Some(1.5),
                None,
                Some(2.5),
                Some(0.0),
            ])),
        ),
    ];
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let file = std::fs::File::create(&src).unwrap();
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let out = dir.path().join("out.tet");
    convert_to_tet(&src, &out).unwrap();
    let nan = f64::NAN;
    for (name, want) in [
        ("signed", [1.0, nan, 2.0, -7.0]),
        ("unsigned", [nan, 2.0, nan, big as f64]),
        ("narrow", [1.0, nan, -2.0, 3.0]),
        ("float", [1.5, nan, 2.5, 0.0]),
    ] {
        let (dtype, bytes) = dataset_bytes(&out, name);
        assert_eq!(dtype, DATASET_DTYPE_TAG_V1.f64, "{name}");
        let got: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, want.map(f64::to_bits), "{name}");
    }
}

#[cfg(any(feature = "tetration-hdf5", feature = "tetration-netcdf"))]
mod cf_and_attrs {
    use std::collections::BTreeMap;
    use std::path::Path;

    use super::dataset_bytes;
    use crate::catalog::read_tet_summary_v1;
    use crate::convert::convert_to_tet;
    use crate::query::{ExecuteQueryOptions, execute_query_json};

    const FILL_KEYS: [(&str, &str); 3] = [
        ("_FillValue", "tetration_source_FillValue"),
        ("missing_value", "tetration_source_missing_value"),
        ("fill_value", "tetration_source_fill_value"),
    ];

    fn attrs(path: &Path, name: &str) -> BTreeMap<String, String> {
        let summary = read_tet_summary_v1(&std::fs::read(path).unwrap()).unwrap();
        summary.metadata.datasets[name].attrs.clone()
    }

    fn non_negative_sum(path: &Path, name: &str) -> f64 {
        let bytes = std::fs::read(path).unwrap();
        let json = format!(r#"{{"dataset":"{name}","filter":{{"ge":0}},"sum":[]}}"#);
        let resp = execute_query_json(
            &json,
            path,
            &bytes,
            ExecuteQueryOptions::execute_no_preview(),
            None,
        )
        .unwrap();
        resp.execution.unwrap().operation_sum.unwrap()
    }

    fn f64_bits(values: &[f64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Datasets named by index into `FILL_KEYS` (each with only that key), `all` with
    /// fills 0, 1, 3 over `[-5, 0, 1, 3, 2]`, and `plain` without CF packing.
    fn assert_cf_fills_retired(path: &Path) {
        for (i, (key, source)) in FILL_KEYS.iter().enumerate() {
            let name = format!("only{i}");
            assert_eq!(
                dataset_bytes(path, &name).1,
                f64_bits(&[1.0, f64::NAN, 7.0]),
                "{key}"
            );
            assert_eq!(non_negative_sum(path, &name), 8.0, "{key}");
            let got = attrs(path, &name);
            assert!(!got.contains_key(*key), "{got:?}");
            assert_eq!(got[*source], "1");
            assert_eq!(got["add_offset"], "5");
        }

        let nan = f64::NAN;
        assert_eq!(
            dataset_bytes(path, "all").1,
            f64_bits(&[0.0, nan, nan, nan, 7.0])
        );
        let got = attrs(path, "all");
        for ((key, source), want) in FILL_KEYS.iter().zip(["0", "1", "3"]) {
            assert!(!got.contains_key(*key), "{got:?}");
            assert_eq!(got[*source], want);
        }

        let (_, single) = dataset_bytes(path, "single");
        let single: Vec<f32> = single
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(single[0], 0.0);
        assert!(single[1].is_nan());

        let plain = attrs(path, "plain");
        assert_eq!(plain["_FillValue"], "0");
        assert_eq!(plain["missing_value"], "0");
        assert!(!plain.contains_key(FILL_KEYS[0].1));
    }

    const RAW: [f64; 3] = [-4.0, 1.0, 2.0];
    const RAW_ALL: [f64; 5] = [-5.0, 0.0, 1.0, 3.0, 2.0];

    #[cfg(feature = "tetration-hdf5")]
    #[test]
    fn hdf5_cf_decode_retires_fill_attrs() {
        use super::h5_attr;

        super::super::ensure_hdf5_no_file_locking();
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.h5");
        {
            let file = hdf5_metno::File::create(&src).unwrap();
            let make = |name: &str, data: &[f64]| {
                file.new_dataset_builder()
                    .with_data(data)
                    .create(name)
                    .unwrap()
            };
            for (i, (key, _)) in FILL_KEYS.iter().enumerate() {
                let ds = make(&format!("only{i}"), &RAW);
                h5_attr(&ds, "add_offset", 5.0f64);
                h5_attr(&ds, key, 1.0f64);
            }
            let all = make("all", &RAW_ALL);
            h5_attr(&all, "add_offset", 5.0f64);
            for ((key, _), fill) in FILL_KEYS.iter().zip([0.0f64, 1.0, 3.0]) {
                h5_attr(&all, key, fill);
            }
            let single = file
                .new_dataset_builder()
                .with_data(&[-5.0f32, 0.0])
                .create("single")
                .unwrap();
            h5_attr(&single, "add_offset", 5.0f32);
            h5_attr(&single, "missing_value", 0.0f32);
            let plain = make("plain", &RAW);
            h5_attr(&plain, "_FillValue", 0.0f64);
            h5_attr(&plain, "missing_value", 0.0f64);
        }
        let out = dir.path().join("out.tet");
        convert_to_tet(&src, &out).unwrap();
        assert_cf_fills_retired(&out);
    }

    #[cfg(feature = "tetration-netcdf")]
    #[test]
    fn netcdf_cf_decode_retires_fill_attrs() {
        super::super::ensure_hdf5_no_file_locking();
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.nc");
        let mut file = netcdf::create(&src).unwrap();
        file.add_dimension("x", 3).unwrap();
        file.add_dimension("y", 5).unwrap();
        file.add_dimension("z", 2).unwrap();
        let mut make = |name: &str, dim: &str, data: &[f64], fills: &[(&str, f64)], cf: bool| {
            let mut var = file.add_variable::<f64>(name, &[dim]).unwrap();
            if cf {
                var.put_attribute("add_offset", 5.0f64).unwrap();
            }
            for &(key, fill) in fills {
                if key == "_FillValue" {
                    var.set_fill_value(fill).unwrap();
                } else {
                    var.put_attribute(key, fill).unwrap();
                }
            }
            var.put_values(data, ..).unwrap();
        };
        for (i, (key, _)) in FILL_KEYS.iter().enumerate() {
            make(&format!("only{i}"), "x", &RAW, &[(key, 1.0)], true);
        }
        make(
            "all",
            "y",
            &RAW_ALL,
            &[
                ("_FillValue", 0.0),
                ("missing_value", 1.0),
                ("fill_value", 3.0),
            ],
            true,
        );
        make(
            "plain",
            "x",
            &RAW,
            &[("_FillValue", 0.0), ("missing_value", 0.0)],
            false,
        );
        let mut single = file.add_variable::<f32>("single", &["z"]).unwrap();
        single.put_attribute("add_offset", 5.0f32).unwrap();
        single.put_attribute("missing_value", 0.0f32).unwrap();
        single.put_values(&[-5.0f32, 0.0], ..).unwrap();
        file.close().unwrap();

        let out = dir.path().join("out.tet");
        convert_to_tet(&src, &out).unwrap();
        assert_cf_fills_retired(&out);
    }

    #[cfg(feature = "tetration-hdf5")]
    #[test]
    fn hdf5_numeric_attrs_keep_full_precision() {
        use super::h5_attr;

        super::super::ensure_hdf5_no_file_locking();
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.h5");
        {
            let file = hdf5_metno::File::create(&src).unwrap();
            let ds = file
                .new_dataset_builder()
                .with_data(&[16_777_217i32, 16_777_216])
                .create("a")
                .unwrap();
            h5_attr(&ds, "_FillValue", 16_777_217i32);
            h5_attr(&ds, "i8", -5i8);
            h5_attr(&ds, "i64", 9_007_199_254_740_993i64);
            h5_attr(&ds, "u32", u32::MAX);
            h5_attr(&ds, "u64", u64::MAX);
            h5_attr(&ds, "f64", 0.1f64);
            h5_attr(&ds, "huge", 1.0e300f64);
            h5_attr(&ds, "f32", 0.1f32);
            h5_attr(&ds, "f32_big", 1.0e20f32);
            h5_attr(&ds, "exact_int", -9999i32);
            h5_attr(&ds, "exact_f64", 2.5f64);
            h5_attr(&ds, "whole_f64", 100.0f64);
            h5_attr(&ds, "inf", f64::INFINITY);
            h5_attr(&ds, "nan", f64::NAN);
            h5_attr(&ds, "flag", true);
        }
        let out = dir.path().join("out.tet");
        convert_to_tet(&src, &out).unwrap();

        let got = attrs(&out, "a");
        for (key, want) in [
            ("_FillValue", "16777217"),
            ("i8", "-5"),
            ("i64", "9007199254740993"),
            ("u32", "4294967295"),
            ("u64", "18446744073709551615"),
            ("f64", "0.1"),
            ("huge", &1.0e300f64.to_string()),
            // Already exact through `f32`: the text must not change.
            ("f32", "0.1"),
            ("f32_big", &1.0e20f32.to_string()),
            ("exact_int", "-9999"),
            ("exact_f64", "2.5"),
            ("whole_f64", "100"),
            ("inf", "inf"),
            ("nan", "NaN"),
            ("flag", "1"),
        ] {
            assert_eq!(got.get(key).map(String::as_str), Some(want), "{key}");
        }
        assert_eq!(non_negative_sum(&out, "a"), 16_777_216.0);
    }
}
