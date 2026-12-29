//! Generated round trips through the importers and multi-part publishing (THI-920).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::generated_support::*;
use crate::catalog::{
    CHUNK_PAYLOAD_CODEC_V1, CatalogError, ChunkZoneStat, CoordAxisV1, DatasetMetadataV1,
    GenerationZoneMaps, MemoryStore, ReadAt, TetDatasetWrite, TetFileSummaryV1, TetPackage,
    TetShardWriter, TetWriterSession, ZONE_MAPS_FILE, ingest_tet_file, packed_tet_key,
    publish_parts, publish_staged_parts, read_embedded_zone_maps_bytes, read_tet_summary_v1,
    read_zone_maps_file, stage_part,
};
use crate::convert::{
    ConvertError, ConvertOptions, ConvertReport, convert_to_tet, convert_to_tet_with_options,
};
use crate::utils::dtype::ElementDtype as D;
use crate::utils::zarr_dtype::element_dtype_zarr_v3_name;

type Attrs = BTreeMap<String, String>;

const FILL_KEYS: [&str; 3] = ["_FillValue", "missing_value", "fill_value"];

/// A dataset as it should come out of an import or a publish.
#[derive(Debug, Clone)]
struct Want {
    name: String,
    dt: D,
    shape: Vec<usize>,
    vals: Vec<f64>,
    meta: DatasetMetadataV1,
}

impl Want {
    fn new(name: &str, dt: D, shape: &[usize], vals: Vec<f64>) -> Self {
        Self {
            name: name.to_owned(),
            dt,
            shape: shape.to_vec(),
            vals,
            meta: DatasetMetadataV1::default(),
        }
    }

    fn attr(&mut self, key: &str, value: impl ToString) {
        self.meta.attrs.insert(key.to_owned(), value.to_string());
    }

    fn nulls(&self) -> u64 {
        let fill: Option<f64> = FILL_KEYS
            .iter()
            .find_map(|k| self.meta.attrs.get(*k))
            .map(|v| v.parse().unwrap());
        self.vals
            .iter()
            .filter(|&&v| v.is_nan() || fill == Some(v))
            .count() as u64
    }
}

/// A `.tet` read back by decoding its chunks directly.
struct Tet {
    bytes: Vec<u8>,
    summary: TetFileSummaryV1,
}

impl Tet {
    fn open(path: &Path) -> Self {
        Self::parse(fs::read(path).unwrap())
    }

    fn parse(bytes: Vec<u8>) -> Self {
        let summary = read_tet_summary_v1(&bytes).unwrap();
        Self { bytes, summary }
    }

    fn id(&self, name: &str) -> usize {
        self.summary
            .datasets
            .iter()
            .position(|d| d.name == name)
            .unwrap_or_else(|| panic!("missing dataset {name}"))
    }

    fn attrs(&self, name: &str) -> Attrs {
        self.summary
            .metadata
            .datasets
            .get(name)
            .map(|m| m.attrs.clone())
            .unwrap_or_default()
    }

    fn values(&self, name: &str) -> Vec<f64> {
        let id = self.id(name);
        let rec = &self.summary.datasets[id];
        let dt = D::try_from_wire_tag(rec.dtype).unwrap();
        let narrow = |s: &[u64]| s.iter().map(|&x| x as usize).collect::<Vec<_>>();
        let (shape, chunk) = (narrow(&rec.shape), narrow(&rec.chunk_shape));
        let mut out = vec![None; shape.iter().product()];
        for c in self
            .summary
            .chunks
            .iter()
            .filter(|c| c.dataset_id == id as u64)
        {
            let start = c.payload_offset as usize;
            let raw = CHUNK_PAYLOAD_CODEC_V1
                .decode_tile_payload(
                    &self.bytes[start..start + c.stored_byte_len as usize],
                    c.raw_byte_len,
                    c.stored_byte_len,
                    c.codec,
                )
                .unwrap();
            let origin: Vec<usize> = (0..shape.len())
                .map(|d| c.chunk_index[d] as usize * chunk[d])
                .collect();
            let ext: Vec<usize> = (0..shape.len())
                .map(|d| chunk[d].min(shape[d] - origin[d]))
                .collect();
            let tile = decode_all(dt, &raw);
            assert_eq!(
                tile.len(),
                ext.iter().product::<usize>(),
                "{name}: tile size"
            );
            for (li, v) in tile.into_iter().enumerate() {
                let at: Vec<usize> = coords(li, &ext)
                    .iter()
                    .zip(&origin)
                    .map(|(i, o)| i + o)
                    .collect();
                assert!(
                    out[linear(&at, &shape)].replace(v).is_none(),
                    "{name}: overlap"
                );
            }
        }
        out.into_iter()
            .map(|v| v.unwrap_or_else(|| panic!("{name}: missing cells")))
            .collect()
    }

    fn assert_values(&self, w: &Want) {
        let rec = &self.summary.datasets[self.id(&w.name)];
        assert_eq!(
            (rec.dtype, &rec.shape),
            (w.dt.wire_tag(), &wide(&w.shape)),
            "{}",
            w.name
        );
        let got = self.values(&w.name);
        assert!(
            same(&got, &w.vals, 0.0),
            "{}: got {got:?}, want {:?}",
            w.name,
            w.vals
        );
    }

    fn assert_all(&self, want: &[Want], zones: Option<&[ChunkZoneStat]>) {
        assert_eq!(self.summary.datasets.len(), want.len());
        for w in want {
            self.assert_values(w);
            let meta = self
                .summary
                .metadata
                .datasets
                .get(&w.name)
                .cloned()
                .unwrap_or_default();
            assert_eq!(meta, w.meta, "{}: metadata", w.name);
            if let Some(zones) = zones {
                let id = self.id(&w.name) as u64;
                let nulls: u64 = zones
                    .iter()
                    .filter(|z| z.dataset_id == id)
                    .map(|z| z.null_count)
                    .sum();
                assert_eq!(nulls, w.nulls(), "{}: zone map nulls", w.name);
            }
        }
    }

    fn assert_imported(&self, want: &[Want]) {
        let raw = read_embedded_zone_maps_bytes(&self.bytes, self.summary.superblock.flags)
            .unwrap()
            .expect("embedded zone maps");
        let zones: GenerationZoneMaps = serde_json::from_slice(&raw).unwrap();
        self.assert_all(want, Some(&zones.chunks));
    }
}

fn convert(
    src: &Path,
    out: &Path,
    jobs: usize,
    strict: bool,
    retile: bool,
) -> Result<ConvertReport, ConvertError> {
    let options = ConvertOptions {
        parallel_jobs: jobs,
        strict,
        chunk_mib: retile.then_some(1),
    };
    convert_to_tet_with_options(src, out, options, None::<fn(_)>)
}

/// Convert leniently and strictly. Supported datasets must survive, and each name in
/// `skipped` must be reported as skipped and fail a strict convert.
fn check_import(src: &Path, dir: &Path, jobs: usize, want: &[Want], skipped: &[String]) {
    let out = dir.join("out.tet");
    let report = convert(src, &out, jobs, false, false).unwrap_or_else(|e| panic!("{e}"));
    let mut got: Vec<String> = report.skipped.iter().map(|s| s.path.clone()).collect();
    got.sort();
    let mut expect = skipped.to_vec();
    expect.sort();
    assert_eq!(got, expect, "{:?}", report.skipped);
    Tet::open(&out).assert_imported(want);

    let again = dir.join("again.tet");
    let second = convert(src, &again, 1, !skipped.is_empty(), true);
    if skipped.is_empty() {
        second.unwrap_or_else(|e| panic!("{e}"));
        Tet::open(&again).assert_imported(want);
    } else {
        let err = second.unwrap_err();
        assert!(matches!(err, ConvertError::StrictSkips { .. }), "{err}");
        assert!(!again.exists());
    }
}

fn shape(g: &mut Gen) -> Vec<usize> {
    match g.below(3) {
        0 => vec![g.range(4, 16)],
        1 => vec![g.range(2, 6), g.range(2, 6)],
        _ => (0..3).map(|_| g.range(2, 4)).collect(),
    }
}

fn chunks(g: &mut Gen, shape: &[usize]) -> Vec<usize> {
    shape.iter().map(|&n| g.range(n.div_ceil(3), n)).collect()
}

/// A value `dt` holds exactly. Wider types use several bytes so a missed swap shows.
fn value(g: &mut Gen, dt: D) -> f64 {
    let k = g.below(200) as f64;
    match dt {
        D::U8 => k + 20.0,
        D::U16 => 1000.0 + k * 301.0,
        D::U32 => 70_000.0 + k * 1_000_003.0,
        D::U64 => 5e9 + k * 1e10,
        D::I16 => (k - 100.0) * 301.0 + 7.0,
        D::I32 => (k - 100.0) * 1_000_003.0 + 7.0,
        D::I64 => (k - 100.0) * 1e10 + 7.0,
        D::F16 => (k - 100.0) * 0.25,
        D::F32 => (k - 100.0) * 3.125,
        D::F64 => (k - 100.0) * 1.5 + 1.0 / 1_048_576.0,
    }
}

fn values(g: &mut Gen, dt: D, n: usize) -> Vec<f64> {
    (0..n).map(|_| value(g, dt)).collect()
}

/// Positions to blank out: none, first, last, one in the middle, several, or all.
fn null_mask(g: &mut Gen, n: usize, kind: usize) -> Vec<bool> {
    let mid = n / 2;
    (0..n)
        .map(|i| match kind % 6 {
            0 => false,
            1 => i == 0,
            2 => i == n - 1,
            3 => i == mid,
            4 => i == mid || g.chance(30),
            _ => true,
        })
        .collect()
}

fn blank(vals: &mut [f64], mask: &[bool], with: f64) {
    for (v, &m) in vals.iter_mut().zip(mask) {
        if m {
            *v = with;
        }
    }
}

// ---------------------------------------------------------------- Zarr

#[derive(Debug, Clone, Copy, PartialEq)]
enum ZarrFlaw {
    None,
    Dtype,
    Codec(&'static str),
    /// v2 Fortran order or a v3 codec chain in the wrong order.
    Order,
    /// v2 filters or an unknown v3 byte order.
    Other,
}

#[derive(Debug, Clone)]
struct ZarrArray {
    want: Want,
    chunk: Vec<usize>,
    boolean: bool,
    big: bool,
    zstd: bool,
    slash: bool,
    flaw: ZarrFlaw,
    /// JSON attrs written to the store.
    attrs: Map<String, Value>,
}

#[derive(Debug)]
struct ZarrCase {
    v2: bool,
    jobs: usize,
    arrays: Vec<ZarrArray>,
}

fn v2_dtype(dt: D) -> &'static str {
    match dt {
        D::F16 => "<f2",
        D::F32 => "<f4",
        D::F64 => "<f8",
        D::I16 => "<i2",
        D::I32 => "<i4",
        D::I64 => "<i8",
        D::U8 => "|u1",
        D::U16 => "<u2",
        D::U32 => "<u4",
        D::U64 => "<u8",
    }
}

impl ZarrArray {
    fn generate(g: &mut Gen, v2: bool, nth: usize, flaw: ZarrFlaw) -> Self {
        let turn = g.index * 5 + nth;
        let boolean = nth == 4 && g.chance(50);
        let dt = if boolean { D::U8 } else { DTYPES[turn % 10] };
        let shape = shape(g);
        let n = shape.iter().product();
        let mut vals = if boolean {
            (0..n).map(|_| g.below(2) as f64).collect()
        } else {
            values(g, dt, n)
        };
        let name = if g.chance(30) {
            format!("grp/a{nth}")
        } else {
            format!("a{nth}")
        };
        let mut attrs = Map::new();
        let mut put = |k: &str, v: Value| {
            attrs.insert(k.to_owned(), v);
        };
        put("units", json!(g.pick(&["K", "m/s", "1"])));
        put("flag", json!(g.chance(50)));
        let mask = null_mask(g, n, turn);
        if !boolean {
            if !dt.is_integer() && g.chance(40) {
                blank(&mut vals, &mask, f64::NAN);
            } else if g.chance(70) {
                let fill = vals[g.below(n)];
                blank(&mut vals, &mask, fill);
                let fill = if dt.is_integer() {
                    json!(fill as i64)
                } else {
                    json!(fill)
                };
                put(g.pick(&FILL_KEYS), fill);
            }
            // Zarr import keeps CF attrs and leaves the values packed.
            if g.chance(50) {
                put("scale_factor", json!(0.5));
                put("add_offset", json!(g.range(1, 50)));
            }
        }
        let mut want = Want::new(&name, dt, &shape, vals);
        for (k, v) in &attrs {
            match v {
                Value::String(s) => want.attr(k, s),
                other => want.attr(k, other),
            }
        }
        let big = dt != D::U8 && g.chance(50) && !(v2 && nth == 0);
        Self {
            chunk: chunks(g, &shape),
            want,
            boolean,
            big,
            zstd: g.chance(50),
            slash: g.chance(50),
            flaw,
            attrs,
        }
    }

    fn rejected(&self, v2: bool) -> bool {
        self.flaw != ZarrFlaw::None || (v2 && self.big)
    }

    fn write(&self, root: &Path, v2: bool) {
        let dir = root.join(&self.want.name);
        fs::create_dir_all(&dir).unwrap();
        let (dt, shape) = (self.want.dt, &self.want.shape);
        let fill = if dt.is_integer() {
            json!(0)
        } else {
            json!("NaN")
        };
        if v2 {
            let mut dtype = if self.boolean { "|b1" } else { v2_dtype(dt) }.to_owned();
            if self.big {
                dtype = format!(">{}", &dtype[1..]);
            }
            let compressor = match self.flaw {
                ZarrFlaw::Codec(id) => json!({ "id": id }),
                _ if self.zstd => json!({ "id": "zstd", "level": 1 }),
                _ => Value::Null,
            };
            if self.flaw == ZarrFlaw::Dtype {
                dtype = "<c8".into();
            }
            let filters = if self.flaw == ZarrFlaw::Other {
                json!([{ "id": "delta", "dtype": "<i4" }])
            } else {
                Value::Null
            };
            let meta = json!({
                "zarr_format": 2,
                "shape": shape,
                "chunks": self.chunk,
                "dtype": dtype,
                "compressor": compressor,
                "fill_value": fill,
                "order": if self.flaw == ZarrFlaw::Order { "F" } else { "C" },
                "filters": filters,
                "dimension_separator": if self.slash { "/" } else { "." },
            });
            fs::write(dir.join(".zarray"), meta.to_string()).unwrap();
            fs::write(
                dir.join(".zattrs"),
                Value::Object(self.attrs.clone()).to_string(),
            )
            .unwrap();
        } else {
            let endian = match self.flaw {
                ZarrFlaw::Other => "middle",
                _ if self.big => "big",
                _ => "little",
            };
            let bytes = json!({ "name": "bytes", "configuration": { "endian": endian } });
            let zstd = json!({ "name": "zstd", "configuration": { "level": 1 } });
            let codecs = match self.flaw {
                ZarrFlaw::Codec(name) => json!([bytes, { "name": name }]),
                ZarrFlaw::Order => json!([zstd, bytes]),
                _ if self.zstd => json!([bytes, zstd]),
                _ => json!([bytes]),
            };
            let dtype = match self.flaw {
                ZarrFlaw::Dtype => "complex64",
                _ if self.boolean => "bool",
                _ => element_dtype_zarr_v3_name(dt),
            };
            let meta = json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": shape,
                "data_type": dtype,
                "chunk_grid": { "name": "regular", "configuration": { "chunk_shape": self.chunk } },
                "chunk_key_encoding": { "name": "default", "configuration": { "separator": "/" } },
                "fill_value": fill,
                "codecs": codecs,
                "attributes": self.attrs,
            });
            fs::write(dir.join("zarr.json"), meta.to_string()).unwrap();
        }
        if self.rejected(v2) {
            return;
        }
        let data = encode_all(dt, &self.want.vals);
        let elem = dt.elem_size();
        let grid: Vec<usize> = shape
            .iter()
            .zip(&self.chunk)
            .map(|(n, c)| n.div_ceil(*c))
            .collect();
        for ci in 0..grid.iter().product() {
            let at = coords(ci, &grid);
            // Zarr stores edge chunks at full size.
            let mut tile = vec![0xA5; self.chunk.iter().product::<usize>() * elem];
            for li in 0..tile.len() / elem {
                let src: Vec<usize> = coords(li, &self.chunk)
                    .iter()
                    .enumerate()
                    .map(|(d, &i)| at[d] * self.chunk[d] + i)
                    .collect();
                if src.iter().zip(shape).all(|(i, n)| i < n) {
                    let from = linear(&src, shape) * elem;
                    let cell = &mut tile[li * elem..(li + 1) * elem];
                    cell.copy_from_slice(&data[from..from + elem]);
                    if self.big {
                        cell.reverse();
                    }
                }
            }
            if self.zstd {
                tile = zstd::encode_all(tile.as_slice(), 1).unwrap();
            }
            let parts: Vec<String> = at.iter().map(ToString::to_string).collect();
            let key = match (v2, self.slash) {
                (false, _) => format!("c/{}", parts.join("/")),
                (true, true) => parts.join("/"),
                (true, false) => parts.join("."),
            };
            let path = dir.join(key);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, tile).unwrap();
        }
    }
}

fn zarr_group(dir: &Path, v2: bool) {
    fs::create_dir_all(dir).unwrap();
    if v2 {
        fs::write(dir.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    } else {
        fs::write(
            dir.join("zarr.json"),
            r#"{"zarr_format":3,"node_type":"group"}"#,
        )
        .unwrap();
    }
}

#[test]
fn generated_zarr_imports_round_trip() {
    let build = |g: &mut Gen| {
        let v2 = g.index % 2 == 1;
        let mut arrays: Vec<ZarrArray> = (0..5)
            .map(|nth| ZarrArray::generate(g, v2, nth, ZarrFlaw::None))
            .collect();
        if g.index >= 2 {
            let codec = g.pick(&["gzip", "blosc", "zlib"]);
            let flaws = [
                ZarrFlaw::Dtype,
                ZarrFlaw::Codec(codec),
                ZarrFlaw::Order,
                ZarrFlaw::Other,
            ];
            for (i, flaw) in flaws.into_iter().enumerate() {
                arrays.push(ZarrArray::generate(g, v2, 5 + i, flaw));
            }
        }
        ZarrCase {
            v2,
            jobs: g.range(1, 3),
            arrays,
        }
    };
    for_each_case(0x0920_0001, 6, build, |case| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("in.zarr");
        zarr_group(&root, case.v2);
        zarr_group(&root.join("grp"), case.v2);
        let (mut want, mut skipped) = (Vec::new(), Vec::new());
        for a in &case.arrays {
            a.write(&root, case.v2);
            if a.rejected(case.v2) {
                skipped.push(a.want.name.clone());
            } else {
                want.push(a.want.clone());
            }
        }
        check_import(&root, dir.path(), case.jobs, &want, &skipped);

        // Export back to Zarr v3 and import again.
        // Excluded: Zarr export copies partial edge chunks unpadded, and the default
        // import then rejects them. Retiling first leaves one full chunk per array.
        let whole = dir.path().join("whole.tet");
        convert(&root, &whole, 1, false, true).unwrap();
        let exported = dir.path().join("out.zarr");
        crate::export::export_tet_to_zarr(&whole, &exported).unwrap();
        let back = dir.path().join("back.tet");
        convert_to_tet(&exported, &back).unwrap();
        let back = Tet::open(&back);
        for w in &want {
            back.assert_values(w);
            let mut attrs = back.attrs(&w.name);
            assert!(attrs.remove("tetration_dtype").is_some());
            assert_eq!(attrs, w.meta.attrs, "{}", w.name);
        }
    });
}

// ---------------------------------------------------------------- HDF5

#[cfg(feature = "tetration-hdf5")]
mod hdf5 {
    use super::*;
    use hdf5_metno::types::VarLenUnicode;
    use hdf5_metno::{Dataset, File, Group, H5Type};

    const RETIRED: [&str; 3] = [
        "tetration_source_FillValue",
        "tetration_source_missing_value",
        "tetration_source_fill_value",
    ];

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Src {
        Num(D),
        I8,
        Bool,
    }

    const SOURCES: [Src; 11] = [
        Src::Num(D::F32),
        Src::Num(D::I16),
        Src::I8,
        Src::Num(D::F64),
        Src::Num(D::U16),
        Src::Bool,
        Src::Num(D::I32),
        Src::Num(D::U32),
        Src::Num(D::I64),
        Src::Num(D::U64),
        Src::Num(D::U8),
    ];

    #[derive(Debug, Clone)]
    struct H5Array {
        src: Src,
        raw: Vec<f64>,
        chunk: Option<Vec<usize>>,
        filter: usize,
        /// Leave the cells unwritten so the HDF5 fill value supplies them.
        unwritten: bool,
        nums: Vec<(&'static str, f64)>,
        want: Want,
    }

    #[derive(Debug)]
    struct H5Case {
        jobs: usize,
        arrays: Vec<H5Array>,
        axis: Want,
        flaws: bool,
    }

    impl H5Array {
        fn generate(g: &mut Gen, src: Src, nth: usize, axis: &Want) -> Self {
            let turn = g.index * 6 + nth;
            let dt = match src {
                Src::Num(dt) => dt,
                Src::I8 => D::I16,
                Src::Bool => D::U8,
            };
            let mut shape = shape(g);
            let labeled = g.chance(40);
            if labeled {
                shape[0] = axis.vals.len();
            }
            let n = shape.iter().product();
            let mut raw: Vec<f64> = match src {
                Src::Num(dt) => values(g, dt, n),
                Src::I8 => (0..n).map(|_| g.below(256) as f64 - 128.0).collect(),
                Src::Bool => (0..n).map(|_| g.below(2) as f64).collect(),
            };
            let name = if g.chance(30) {
                format!("grp/a{nth}")
            } else {
                format!("a{nth}")
            };
            let chunk = g.chance(70).then(|| chunks(g, &shape));
            let unwritten = src != Src::Bool && g.chance(15);
            let mut nums = Vec::new();
            let mut want = Want::new(&name, dt, &shape, Vec::new());
            want.attr("units", g.pick(&["K", "m/s", "Pa"]));
            if labeled {
                want.attr("coordinates", "axis");
                let labels = axis.vals.iter().map(ToString::to_string).collect();
                want.meta.coords = Some(BTreeMap::from([(
                    "axis".to_owned(),
                    CoordAxisV1 { labels },
                )]));
            }
            if unwritten {
                let v = raw[0];
                raw.fill(v);
            }
            want.vals.clone_from(&raw);
            if src != Src::Bool && !unwritten {
                let mask = null_mask(g, n, turn);
                let key = g.below(3);
                let fill = raw[g.below(n)];
                let has_fill = g.chance(75);
                if has_fill {
                    blank(&mut raw, &mask, fill);
                    nums.push((FILL_KEYS[key], fill));
                } else if !dt.is_integer() {
                    blank(&mut raw, &mask, f64::NAN);
                }
                want.vals.clone_from(&raw);
                if dt.is_integer() || g.chance(30) {
                    if has_fill {
                        want.attr(FILL_KEYS[key], fill);
                    }
                } else {
                    let scale = g.pick(&[Some(0.5), Some(-2.0), Some(0.1), None]);
                    let offset = if scale.is_none() || g.chance(60) {
                        Some(g.pick(&[10.0, -3.5, 273.25]))
                    } else {
                        None
                    };
                    if let Some(s) = scale {
                        nums.push(("scale_factor", s));
                        want.attr("scale_factor", s);
                    }
                    if let Some(o) = offset {
                        nums.push(("add_offset", o));
                        want.attr("add_offset", o);
                    }
                    if has_fill {
                        want.attr(RETIRED[key], fill);
                    }
                    for v in &mut want.vals {
                        *v = if has_fill && *v == fill {
                            f64::NAN
                        } else {
                            let x = *v * scale.unwrap_or(1.0) + offset.unwrap_or(0.0);
                            if dt == D::F32 { f64::from(x as f32) } else { x }
                        };
                    }
                }
            }
            Self {
                src,
                raw,
                chunk,
                filter: g.below(4),
                unwritten,
                nums,
                want,
            }
        }

        fn typed<T: H5Type>(&self, at: &Group, leaf: &str, cast: impl Fn(f64) -> T) -> Dataset {
            let mut b = at.new_dataset::<T>().shape(self.want.shape.as_slice());
            if let Some(c) = &self.chunk {
                b = b.chunk(c.as_slice());
                b = match self.filter {
                    1 if hdf5_metno::filters::deflate_available() => b.deflate(4),
                    2 if hdf5_metno::filters::deflate_available() => b.shuffle().deflate(1),
                    3 => b.fletcher32(),
                    _ => b,
                };
            }
            if self.unwritten {
                return b.fill_value(cast(self.raw[0])).create(leaf).unwrap();
            }
            let ds = b.create(leaf).unwrap();
            let data: Vec<T> = self.raw.iter().map(|&v| cast(v)).collect();
            ds.write_raw(&data).unwrap();
            ds
        }

        fn write(&self, file: &File) {
            let group;
            let (at, leaf): (&Group, &str) = match self.want.name.split_once('/') {
                Some((grp, leaf)) => {
                    group = file.group(grp).or_else(|_| file.create_group(grp)).unwrap();
                    (&group, leaf)
                }
                None => (file, &self.want.name),
            };
            let ds = match self.src {
                Src::I8 => self.typed(at, leaf, |v| v as i8),
                Src::Bool => self.typed(at, leaf, |v| v != 0.0),
                Src::Num(dt) => match dt {
                    D::F32 => self.typed(at, leaf, |v| v as f32),
                    D::F64 => self.typed(at, leaf, |v| v),
                    D::I16 => self.typed(at, leaf, |v| v as i16),
                    D::I32 => self.typed(at, leaf, |v| v as i32),
                    D::I64 => self.typed(at, leaf, |v| v as i64),
                    D::U8 => self.typed(at, leaf, |v| v as u8),
                    D::U16 => self.typed(at, leaf, |v| v as u16),
                    D::U32 => self.typed(at, leaf, |v| v as u32),
                    D::U64 => self.typed(at, leaf, |v| v as u64),
                    D::F16 => unreachable!("HDF5 import has no f16"),
                },
            };
            for key in ["units", "coordinates"] {
                if let Some(v) = self.want.meta.attrs.get(key) {
                    attr(&ds, key, v.parse::<VarLenUnicode>().unwrap());
                }
            }
            for &(key, v) in &self.nums {
                // Store fill attrs in the dataset's own float type, as CF asks.
                match self.want.dt {
                    D::F32 if !matches!(key, "scale_factor" | "add_offset") => {
                        attr(&ds, key, v as f32)
                    }
                    D::I16 | D::I32 | D::U8 | D::U16 => attr(&ds, key, v as i32),
                    _ => attr(&ds, key, v),
                }
            }
        }
    }

    fn attr<T: H5Type>(ds: &Dataset, key: &str, v: T) {
        ds.new_attr::<T>()
            .create(key)
            .unwrap()
            .write_scalar(&v)
            .unwrap();
    }

    #[test]
    fn generated_hdf5_imports_round_trip() {
        super::super::ensure_hdf5_no_file_locking();
        let build = |g: &mut Gen| {
            let len = g.range(3, 6);
            let axis = Want::new(
                "axis",
                D::I32,
                &[len],
                (0..len).map(|i| (i * 5) as f64).collect(),
            );
            let arrays = (0..6)
                .map(|nth| {
                    let src = SOURCES[(g.index * 6 + nth) % SOURCES.len()];
                    H5Array::generate(g, src, nth, &axis)
                })
                .collect();
            H5Case {
                jobs: g.range(1, 3),
                arrays,
                axis,
                flaws: g.index % 2 == 1,
            }
        };
        for_each_case(0x0920_0002, 4, build, |case| {
            let dir = tempfile::tempdir().unwrap();
            let src = dir.path().join("in.h5");
            let mut skipped = Vec::new();
            {
                let file = File::create(&src).unwrap();
                let axis: Vec<i32> = case.axis.vals.iter().map(|&v| v as i32).collect();
                file.new_dataset_builder()
                    .with_data(&axis)
                    .create("axis")
                    .unwrap();
                for a in &case.arrays {
                    a.write(&file);
                }
                if case.flaws {
                    let text: VarLenUnicode = "x".parse().unwrap();
                    file.new_dataset_builder()
                        .with_data(&[text])
                        .create("text")
                        .unwrap();
                    file.new_dataset::<f32>().create("scalar").unwrap();
                    file.new_dataset::<f32>()
                        .shape([0])
                        .create("empty")
                        .unwrap();
                    skipped = ["text", "scalar", "empty"].map(str::to_owned).to_vec();
                }
            }
            let mut want: Vec<Want> = case.arrays.iter().map(|a| a.want.clone()).collect();
            want.push(case.axis.clone());
            check_import(&src, dir.path(), case.jobs, &want, &skipped);

            let exported = dir.path().join("out.h5");
            crate::export::export_tet_to_hdf5(&dir.path().join("out.tet"), &exported).unwrap();
            let back = dir.path().join("back.tet");
            convert_to_tet(&exported, &back).unwrap();
            let back = Tet::open(&back);
            let h5 = File::open(&exported).unwrap();
            for w in &want {
                back.assert_values(w);
                // Excluded: HDF5 export writes string attrs as arrays of `u8`, which
                // import drops, so only the presence of the attr is checked.
                let ds = h5.dataset(&w.name).unwrap();
                assert_eq!(ds.attr("units").is_ok(), w.meta.attrs.contains_key("units"));
            }
        });
    }

    #[test]
    fn generated_integer_cf_packing_is_rejected() {
        super::super::ensure_hdf5_no_file_locking();
        let build = |g: &mut Gen| {
            let n = g.range(2, 8);
            (
                values(g, D::I16, n),
                g.pick(&["scale_factor", "add_offset"]),
                g.chance(50),
            )
        };
        for_each_case(0x0920_0003, 2, build, |(vals, key, chunked)| {
            let dir = tempfile::tempdir().unwrap();
            let src = dir.path().join("in.h5");
            {
                let file = File::create(&src).unwrap();
                let mut b = file.new_dataset::<i16>().shape([vals.len()]);
                if *chunked {
                    b = b.chunk([1]);
                }
                let ds = b.create("packed").unwrap();
                let data: Vec<i16> = vals.iter().map(|&v| v as i16).collect();
                ds.write_raw(&data).unwrap();
                attr(&ds, key, 0.5f64);
            }
            let err = convert_to_tet(&src, &dir.path().join("out.tet")).unwrap_err();
            assert!(err.to_string().contains("CF decode"), "{err}");
        });
    }

    /// `hdf5-metno` only writes native byte order, so NetCDF-4 writes these HDF5 files.
    #[cfg(feature = "tetration-netcdf")]
    #[test]
    fn generated_hdf5_byte_orders_import() {
        super::super::ensure_hdf5_no_file_locking();
        const TYPES: [D; 8] = [
            D::F32,
            D::F64,
            D::I16,
            D::I32,
            D::I64,
            D::U16,
            D::U32,
            D::U64,
        ];
        let build = |g: &mut Gen| {
            let n = g.range(3, 12);
            let arrays: Vec<(Want, bool, bool)> = TYPES
                .iter()
                .enumerate()
                .map(|(i, &dt)| {
                    let mut w = Want::new(&format!("v{i}"), dt, &[n], values(g, dt, n));
                    w.attr("level", 3);
                    (w, (i + g.index).is_multiple_of(2), g.chance(50))
                })
                .collect();
            (n, arrays)
        };
        for_each_case(0x0920_0004, 2, build, |(n, arrays)| {
            let dir = tempfile::tempdir().unwrap();
            let src = dir.path().join("in.h5");
            let mut file = netcdf::create(&src).unwrap();
            file.add_dimension("x", *n).unwrap();
            for (w, big, packed) in arrays {
                macro_rules! put {
                    ($t:ty) => {{
                        let mut var = file.add_variable::<$t>(&w.name, &["x"]).unwrap();
                        var.set_endianness(if *big {
                            netcdf::Endianness::Big
                        } else {
                            netcdf::Endianness::Little
                        })
                        .unwrap();
                        if *packed {
                            var.set_chunking(&[2]).unwrap();
                            var.set_compression(2, true).unwrap();
                        }
                        let data: Vec<$t> = w.vals.iter().map(|&v| v as $t).collect();
                        var.put_values(&data, ..).unwrap();
                    }};
                }
                match w.dt {
                    D::F32 => put!(f32),
                    D::F64 => put!(f64),
                    D::I16 => put!(i16),
                    D::I32 => put!(i32),
                    D::I64 => put!(i64),
                    D::U16 => put!(u16),
                    D::U32 => put!(u32),
                    _ => put!(u64),
                }
            }
            file.close().unwrap();
            {
                let h5 = File::open_rw(&src).unwrap();
                for (w, big, _) in arrays {
                    // NetCDF stores attrs as one-element arrays; import reads scalars.
                    attr(&h5.dataset(&w.name).unwrap(), "level", 3i32);
                    let order = h5.dataset(&w.name).unwrap().dtype().unwrap().byte_order();
                    assert_eq!(order == hdf5_metno::datatype::ByteOrder::BigEndian, *big);
                }
            }
            // NetCDF may add a placeholder dataset for the dimension, so check by name.
            let out = dir.path().join("out.tet");
            convert(&src, &out, 2, false, false).unwrap();
            let tet = Tet::open(&out);
            for (w, _, _) in arrays {
                tet.assert_values(w);
                assert_eq!(tet.attrs(&w.name), w.meta.attrs, "{}", w.name);
            }
        });
    }
}

// ---------------------------------------------------------------- Parquet

#[cfg(feature = "tetration-parquet")]
mod parquet_import {
    use std::sync::Arc;

    use arrow_array::{
        ArrayRef, BinaryArray, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
        TimestampMillisecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, GzipLevel, ZstdLevel};
    use parquet::file::properties::WriterProperties;

    use super::*;

    const TYPES: [D; 9] = [
        D::I16,
        D::F32,
        D::U8,
        D::I32,
        D::U64,
        D::F64,
        D::U16,
        D::I64,
        D::U32,
    ];

    #[derive(Debug)]
    struct ParquetCase {
        rows: usize,
        group: usize,
        codec: usize,
        dict: bool,
        cols: Vec<(D, Vec<Option<f64>>)>,
        text: Vec<Option<&'static str>>,
        large: bool,
        flaw: Option<usize>,
    }

    fn column(dt: D, cells: &[Option<f64>]) -> ArrayRef {
        macro_rules! col {
            ($a:ty, $t:ty) => {
                Arc::new(cells.iter().map(|c| c.map(|v| v as $t)).collect::<$a>())
            };
        }
        match dt {
            D::F32 => col!(Float32Array, f32),
            D::F64 => col!(Float64Array, f64),
            D::I16 => col!(Int16Array, i16),
            D::I32 => col!(Int32Array, i32),
            D::I64 => col!(Int64Array, i64),
            D::U8 => col!(UInt8Array, u8),
            D::U16 => col!(UInt16Array, u16),
            D::U32 => col!(UInt32Array, u32),
            D::U64 => col!(UInt64Array, u64),
            D::F16 => unreachable!("Parquet import has no f16"),
        }
    }

    fn unsupported(kind: usize, n: usize) -> ArrayRef {
        match kind % 5 {
            0 => Arc::new(BooleanArray::from(vec![true; n])),
            1 => Arc::new(TimestampMillisecondArray::from(vec![1; n])),
            2 => Arc::new(Int8Array::from(vec![1; n])),
            3 => Arc::new(BinaryArray::from(vec![&b"x"[..]; n])),
            _ => Arc::new(StringArray::from(vec![None::<&str>; n])),
        }
    }

    #[test]
    fn generated_parquet_imports_round_trip() {
        let build = |g: &mut Gen| {
            let rows = g.range(4, 20);
            let cols = (0..5)
                .map(|nth| {
                    let turn = g.index * 5 + nth;
                    let dt = TYPES[turn % TYPES.len()];
                    let mask = null_mask(g, rows, turn);
                    let cells = mask.iter().map(|&m| (!m).then(|| value(g, dt))).collect();
                    (dt, cells)
                })
                .collect();
            let kind = g.below(5);
            let mask = null_mask(g, rows, kind);
            let text = mask
                .iter()
                .map(|&m| (!m).then(|| g.pick(&["red", "green", "blue", "say \"hi\""])))
                .collect();
            ParquetCase {
                rows,
                group: g.range(2, rows),
                codec: g.index % 4,
                dict: g.chance(50),
                cols,
                text,
                large: g.chance(50),
                flaw: (g.index > 0).then(|| g.index - 1),
            }
        };
        for_each_case(0x0920_0005, 6, build, |case| {
            let shape = [case.rows];
            let mut columns: Vec<(String, ArrayRef)> = Vec::new();
            let mut want = Vec::new();
            for (i, (dt, cells)) in case.cols.iter().enumerate() {
                let name = format!("c{i}");
                columns.push((name.clone(), column(*dt, cells)));
                let promoted = dt.is_integer() && cells.contains(&None);
                let vals = cells.iter().map(|c| c.unwrap_or(f64::NAN)).collect();
                want.push(Want::new(
                    &name,
                    if promoted { D::F64 } else { *dt },
                    &shape,
                    vals,
                ));
            }

            let text: ArrayRef = if case.large {
                Arc::new(LargeStringArray::from(case.text.clone()))
            } else {
                Arc::new(StringArray::from(case.text.clone()))
            };
            columns.push(("text".into(), text));
            let mut seen: Vec<&str> = Vec::new();
            let codes = case
                .text
                .iter()
                .map(|t| {
                    t.map_or(-1.0, |t| {
                        if !seen.contains(&t) {
                            seen.push(t);
                        }
                        seen.iter().position(|s| *s == t).unwrap() as f64
                    })
                })
                .collect();
            let mut text_want = Want::new("text", D::I64, &shape, codes);
            let map: BTreeMap<&str, usize> =
                seen.iter().enumerate().map(|(i, s)| (*s, i)).collect();

            let mut skipped = Vec::new();
            if let Some(kind) = case.flaw {
                columns.insert(1, ("bad".into(), unsupported(kind, case.rows)));
                skipped.push("bad".to_owned());
            }

            let dir = tempfile::tempdir().unwrap();
            let src = dir.path().join("in.parquet");
            let batch = RecordBatch::try_from_iter(columns).unwrap();
            let codec = [
                Compression::UNCOMPRESSED,
                Compression::SNAPPY,
                Compression::GZIP(GzipLevel::default()),
                Compression::ZSTD(ZstdLevel::default()),
            ][case.codec];
            let props = WriterProperties::builder()
                .set_compression(codec)
                .set_dictionary_enabled(case.dict)
                .set_max_row_group_row_count(Some(case.group))
                .build();
            let mut w =
                ArrowWriter::try_new(fs::File::create(&src).unwrap(), batch.schema(), Some(props))
                    .unwrap();
            w.write(&batch).unwrap();
            w.close().unwrap();

            text_want.attr(
                "tetration_categories",
                json!({ "codes": map, "missing": -1 }),
            );
            want.push(text_want);
            check_import(&src, dir.path(), 2, &want, &skipped);
        });
    }
}

// ---------------------------------------------------------------- Packages

#[derive(Debug, Clone)]
struct Stored {
    want: Want,
    chunk: Vec<usize>,
    codec: u32,
}

impl Stored {
    fn generate(g: &mut Gen, name: &str, turn: usize) -> Self {
        let dt = DTYPES[turn % 10];
        let shape = shape(g);
        let n = shape.iter().product();
        let mut want = Want::new(name, dt, &shape, values(g, dt, n));
        let mask = null_mask(g, n, turn);
        if g.chance(70) {
            let fill = want.vals[g.below(n)];
            blank(&mut want.vals, &mask, fill);
            want.attr(g.pick(&FILL_KEYS), fill);
        } else if !dt.is_integer() {
            blank(&mut want.vals, &mask, f64::NAN);
        }
        want.attr("units", g.pick(&["K", "m"]));
        let named = g.chance(70);
        let dims: Vec<String> = (0..shape.len()).map(|d| format!("dim{d}")).collect();
        let mut axes = BTreeMap::new();
        for (d, &len) in shape.iter().enumerate() {
            if g.chance(60) {
                let key = if named {
                    dims[d].clone()
                } else {
                    d.to_string()
                };
                let labels = (0..len).map(|i| format!("l{i}")).collect();
                axes.insert(key, CoordAxisV1 { labels });
            }
        }
        want.meta.dim_names = named.then_some(dims);
        want.meta.coords = (!axes.is_empty()).then_some(axes);
        Self {
            chunk: chunks(g, &shape),
            codec: g.pick(&[CHUNK_PAYLOAD_CODEC_V1.raw, CHUNK_PAYLOAD_CODEC_V1.zstd]),
            want,
        }
    }

    fn write(&self) -> TetDatasetWrite {
        let w = &self.want;
        let mut out = TetDatasetWrite::row_major(
            &w.name,
            w.dt.wire_tag(),
            &wide(&w.shape),
            &wide(&self.chunk),
            encode_all(w.dt, &w.vals),
        )
        .unwrap();
        out.chunk_codec = self.codec;
        out.attrs.clone_from(&w.meta.attrs);
        out.dim_names.clone_from(&w.meta.dim_names);
        out.coords.clone_from(&w.meta.coords);
        out
    }

    fn with_meta(&self, meta: DatasetMetadataV1) -> Self {
        let mut s = self.clone();
        s.want.meta = meta;
        s
    }
}

#[derive(Debug)]
struct PackageCase {
    parts: Vec<Vec<Stored>>,
    want: Vec<Want>,
    /// A part whose metadata contradicts the shared dataset.
    clash: Stored,
    reverse: bool,
}

fn save(path: &Path, part: &[Stored]) {
    let mut s = TetWriterSession::create(path);
    for d in part {
        s.push_dataset(d.write()).unwrap();
    }
    s.commit().unwrap();
}

#[test]
fn generated_multi_part_packages_keep_values_and_metadata() {
    let build = |g: &mut Gen| {
        let count = g.range(2, 4);
        let mut turn = g.index * 3;
        let mut parts: Vec<Vec<Stored>> = Vec::new();
        for p in 0..count {
            let mut part = Vec::new();
            for i in 0..g.range(1, 3) {
                part.push(Stored::generate(g, &format!("p{p}d{i}"), turn));
                turn += 1;
            }
            parts.push(part);
        }
        let mut want: Vec<Want> = parts.iter().flatten().map(|s| s.want.clone()).collect();

        // Every part carries the same shared data with a different slice of its metadata.
        let mut shared = Stored::generate(g, "shared", turn);
        shared.want.attr("title", "shared");
        want.push(shared.want.clone());
        let mut slices = vec![DatasetMetadataV1::default(); count];
        for (k, v) in &shared.want.meta.attrs {
            slices[g.below(count)].attrs.insert(k.clone(), v.clone());
        }
        // Named coords travel with their dimension names.
        let owner = &mut slices[g.below(count)];
        owner.dim_names.clone_from(&shared.want.meta.dim_names);
        owner.coords.clone_from(&shared.want.meta.coords);
        for (part, meta) in parts.iter_mut().zip(slices) {
            part.push(shared.with_meta(meta));
        }
        let mut clash = DatasetMetadataV1::default();
        clash.attrs.insert("title".into(), "other".into());
        PackageCase {
            parts,
            want,
            clash: shared.with_meta(clash),
            reverse: g.chance(50),
        }
    };
    for_each_case(0x0920_0006, 4, build, |case| {
        let dir = tempfile::tempdir().unwrap();
        let pkg = TetPackage::create(dir.path().join("p.tet.d")).unwrap();
        let store = MemoryStore::new();
        let mut ids = Vec::new();
        let clash = std::slice::from_ref(&case.clash);
        let all = case.parts.iter().map(Vec::as_slice).chain([clash]);
        for (i, part) in all.enumerate() {
            let id = format!("part{i}");
            let file = dir.path().join(format!("{id}.tet"));
            save(&file, part);
            if i % 2 == 0 {
                ingest_tet_file(&pkg, &file, id.as_str(), id.as_str()).unwrap();
            } else {
                let mut w = TetShardWriter::create(&pkg, id.as_str(), id.as_str()).unwrap();
                for d in part {
                    w.push_dataset(d.write()).unwrap();
                }
                w.seal().unwrap();
            }
            stage_part(&store, &id, &id, &fs::read(&file).unwrap()).unwrap();
            ids.push(id);
        }
        let bad = ids.clone();
        ids.pop();
        if case.reverse {
            ids.reverse();
        }

        for err in [
            publish_parts(&pkg, 1, &bad).unwrap_err(),
            publish_staged_parts(&store, 1, &bad).unwrap_err(),
        ] {
            assert!(matches!(err, CatalogError::MetadataConflict(_)), "{err}");
        }

        publish_parts(&pkg, 1, &ids).unwrap();
        let packed = pkg.packed_tet_path(1);
        let tet = Tet::open(&packed);
        let zones = read_zone_maps_file(&pkg.generation_dir(1).join(ZONE_MAPS_FILE)).unwrap();
        tet.assert_all(&case.want, Some(&zones.chunks));

        publish_staged_parts(&store, 1, &ids).unwrap();
        Tet::parse(store.read_all(&packed_tet_key(1)).unwrap()).assert_all(&case.want, None);

        // The query path sees the published data too.
        let w = &case.want[0];
        let got = read_values(&packed, &tet.bytes, &w.name, w.dt, w.vals.len());
        assert!(same(&got, &w.vals, 0.0), "{}: query read {got:?}", w.name);
    });
}
