//! Publish carries forward the datasets of `CURRENT`, with or without GC (THI-903).
//!
//! Each scenario runs on the local and the object-store path.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;

use crate::catalog::store::{generation_manifest_key, read_generation_manifest};
use crate::catalog::{
    CatalogError, DATASET_DTYPE_TAG_V1, DatasetClaim, DatasetMetadataV1, FooterBlobV1, GcOptions,
    GenerationManifest, LocalStore, MemoryStore, ObjectMeta, PartMeta, PruneOptions,
    PublishGeneration, PublishOptions, PublishPartsOptions, RawArrayWrite, ReadAt, TetMetadataV1,
    TetPackage, WritePart, dry_run_publish_parts_with_options, dry_run_publish_staged_parts,
    ingest_tet_file, list_sealed_parts, packed_tet_key, prune_store, publish_parts_with_options,
    publish_staged_parts, publish_staged_parts_with_dataset_options, read_tet_summary_v1,
    seal_staged_generation, stage_part, write_footer_blob, write_multi_raw_array_file,
    write_sparse_raw_array_file,
};

enum Backend {
    Local(TetPackage),
    Store(MemoryStore),
}

struct Pkg {
    dir: tempfile::TempDir,
    backend: Backend,
    gc: bool,
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn ids(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn replace(name: &str) -> PublishPartsOptions {
    PublishPartsOptions {
        replace: ids(&[name]),
        drop: Vec::new(),
    }
}

fn drop_ds(name: &str) -> PublishPartsOptions {
    PublishPartsOptions {
        replace: Vec::new(),
        drop: ids(&[name]),
    }
}

/// Dataset name → (chunks, `units` attr).
type Content = BTreeMap<String, (BTreeMap<u64, Vec<f32>>, Option<String>)>;

fn content(bytes: &[u8]) -> Content {
    let summary = read_tet_summary_v1(bytes).unwrap();
    let mut out = Content::new();
    for (i, ds) in summary.datasets.iter().enumerate() {
        let chunks = summary
            .chunks
            .iter()
            .filter(|c| c.dataset_id == i as u64)
            .map(|c| {
                let start = c.payload_offset as usize;
                let raw = &bytes[start..start + c.stored_byte_len as usize];
                let vals = raw
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                (c.chunk_index[0], vals)
            })
            .collect();
        let units = summary
            .metadata
            .datasets
            .get(&ds.name)
            .and_then(|m| m.attrs.get("units").cloned());
        out.insert(ds.name.clone(), (chunks, units));
    }
    out
}

fn units_meta(name: &str, units: &str) -> TetMetadataV1 {
    let meta = DatasetMetadataV1 {
        attrs: BTreeMap::from([("units".to_owned(), units.to_owned())]),
        ..DatasetMetadataV1::default()
    };
    TetMetadataV1 {
        file: None,
        datasets: BTreeMap::from([(name.to_owned(), meta)]),
    }
}

fn set_units(path: &std::path::Path, name: &str, units: &str) {
    let footer = FooterBlobV1 {
        history: Vec::new(),
        metadata: Some(units_meta(name, units)),
        metadata_ref: None,
    };
    write_footer_blob(path, &footer).unwrap();
}

impl Pkg {
    fn store(&self) -> &dyn crate::catalog::PackageStore {
        match &self.backend {
            Backend::Local(p) => p.store(),
            Backend::Store(s) => s,
        }
    }

    fn stage_file(&self, id: &str, path: &std::path::Path) -> PartMeta {
        match &self.backend {
            Backend::Local(p) => ingest_tet_file(p, path, id, id).unwrap(),
            Backend::Store(s) => stage_part(s, id, id, &fs::read(path).unwrap()).unwrap(),
        }
    }

    /// Stage a full-grid part holding one dataset.
    fn stage(&self, id: &str, name: &str, vals: &[f32], units: Option<&str>) {
        let path = self.dir.path().join("src.tet");
        let data = f32_le(vals);
        let shape = [vals.len() as u64];
        let spec = RawArrayWrite::from_tensor(
            name,
            DATASET_DTYPE_TAG_V1.f32,
            &shape,
            &shape,
            0,
            &data,
            None,
        );
        write_multi_raw_array_file(&path, &[spec]).unwrap();
        if let Some(units) = units {
            set_units(&path, name, units);
        }
        self.stage_file(id, &path);
    }

    /// Stage one chunk of `grid`, a dataset of four one-element chunks.
    fn stage_shard(&self, id: &str, chunk: u64, value: f32) {
        let path = self.dir.path().join("src.tet");
        let dtype = DATASET_DTYPE_TAG_V1.f32;
        let data = f32_le(&[value]);
        write_sparse_raw_array_file(&path, "grid", dtype, &[4], &[1], &[(chunk, &data)]).unwrap();
        set_units(&path, "grid", "K");
        let mut meta = self.stage_file(id, &path);
        meta.claims = vec![DatasetClaim::ranges(
            "grid",
            dtype,
            &[4],
            &[1],
            vec![[chunk, chunk + 1]],
        )];
        self.store()
            .write_part(
                &format!("staging/{id}/PART_META.json"),
                &serde_json::to_vec(&meta).unwrap(),
            )
            .unwrap();
    }

    fn staged(&self) -> Vec<String> {
        match &self.backend {
            Backend::Local(p) => list_sealed_parts(p)
                .unwrap()
                .into_iter()
                .map(|(_, m)| m.part_id)
                .collect(),
            Backend::Store(s) => s
                .list_prefix("staging/")
                .unwrap()
                .iter()
                .filter_map(|k| k.strip_suffix("/PART_META.json"))
                .map(|k| k.trim_start_matches("staging/").to_owned())
                .collect(),
        }
    }

    fn current(&self) -> Option<u64> {
        self.store().current_generation().unwrap()
    }

    /// Publish, asserting that the dry run reaches the same verdict.
    fn try_publish(
        &self,
        parts: &[String],
        opts: &PublishPartsOptions,
    ) -> Result<GenerationManifest, CatalogError> {
        let before = self.current();
        let g = before.map_or(1, |g| g + 1);
        let (dry, real) = match &self.backend {
            Backend::Local(p) => (
                dry_run_publish_parts_with_options(p, g, parts, opts),
                publish_parts_with_options(p, g, parts, opts),
            ),
            Backend::Store(s) => (
                dry_run_publish_staged_parts(s, g, parts, opts),
                publish_staged_parts_with_dataset_options(
                    s,
                    g,
                    parts,
                    &PublishOptions::default(),
                    opts,
                ),
            ),
        };
        assert_eq!(
            dry.as_ref().map_err(ToString::to_string).err(),
            real.as_ref().map_err(ToString::to_string).err()
        );
        assert!(self.store().list_prefix("publishing/").unwrap().is_empty());
        if real.is_err() {
            assert_eq!(self.current(), before);
        }
        real
    }

    fn publish(&self, parts: &[&str], opts: &PublishPartsOptions) -> GenerationManifest {
        let manifest = self.try_publish(&ids(parts), opts).unwrap();
        assert_eq!(manifest.part_ids, ids(parts));
        self.maybe_gc();
        manifest
    }

    /// Publish everything staged, as `tet publish` does by default.
    fn publish_all(&self, opts: &PublishPartsOptions) -> Result<GenerationManifest, CatalogError> {
        let result = self.try_publish(&self.staged(), opts);
        if result.is_ok() {
            self.maybe_gc();
        }
        result
    }

    fn collect(&self) {
        match &self.backend {
            Backend::Local(p) => {
                p.gc(&GcOptions { apply: true }).unwrap();
            }
            Backend::Store(s) => {
                prune_store(s, &PruneOptions::default().apply()).unwrap();
            }
        }
        assert!(self.staged().is_empty());
    }

    fn maybe_gc(&self) {
        if self.gc {
            self.collect();
        }
    }

    fn content(&self) -> Content {
        let g = self.current().unwrap();
        content(&self.store().read_all(&packed_tet_key(g)).unwrap())
    }

    /// Verify accepts only complete chunk grids.
    fn assert_verifies(&self) {
        if let Backend::Local(p) = &self.backend {
            let report = crate::verify::verify_tet_package(p.root()).unwrap();
            assert!(report.ok, "{:?}", report.findings);
        }
    }

    fn names(&self) -> Vec<String> {
        self.content().into_keys().collect()
    }

    fn strip_lineage(&self) {
        let g = self.current().unwrap();
        let mut manifest = read_generation_manifest(self.store(), g).unwrap().unwrap();
        manifest.lineage = None;
        self.store()
            .write_part(
                &generation_manifest_key(g),
                &serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
    }
}

/// Run `scenario` on both backends, with and without GC, and require equal results.
fn everywhere(scenario: impl Fn(&Pkg) -> Content) {
    let mut first: Option<Content> = None;
    for local in [true, false] {
        for gc in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let backend = if local {
                Backend::Local(TetPackage::create(dir.path().join("p.tet.d")).unwrap())
            } else {
                Backend::Store(MemoryStore::new())
            };
            let got = scenario(&Pkg { dir, backend, gc });
            match &first {
                Some(want) => assert_eq!(&got, want, "local={local} gc={gc}"),
                None => first = Some(got),
            }
        }
    }
}

const NONE: PublishPartsOptions = PublishPartsOptions {
    replace: Vec::new(),
    drop: Vec::new(),
};

#[test]
fn append_keeps_published_datasets_and_metadata() {
    everywhere(|p| {
        p.stage("b", "b", &[1.0, 2.0], Some("K"));
        let m1 = p.publish_all(&NONE).unwrap();
        assert_eq!(m1.lineage.unwrap().base_generation, None);
        // Sorts before the published part, so order must come from CURRENT.
        p.stage("a", "a", &[3.0, 4.0], Some("Pa"));
        let m2 = p.publish_all(&NONE).unwrap();
        assert_eq!(m2.lineage.unwrap().base_generation, Some(1));
        p.stage("c", "c", &[5.0], None);
        p.publish(&["c"], &NONE);

        let bytes = p.store().read_all(&packed_tet_key(3)).unwrap();
        let order: Vec<String> = read_tet_summary_v1(&bytes)
            .unwrap()
            .datasets
            .into_iter()
            .map(|d| d.name)
            .collect();
        assert_eq!(order, ["b", "a", "c"]);
        p.assert_verifies();
        let got = p.content();
        assert_eq!(got["b"].0[&0], [1.0, 2.0]);
        assert_eq!(got["b"].1.as_deref(), Some("K"));
        assert_eq!(got["a"].1.as_deref(), Some("Pa"));
        got
    });
}

#[test]
fn sharded_dataset_keeps_earlier_chunks() {
    everywhere(|p| {
        p.stage_shard("s0", 0, 1.0);
        p.stage_shard("s1", 1, 2.0);
        p.publish_all(&NONE).unwrap();
        p.stage_shard("s2", 2, 3.0);
        p.publish_all(&NONE).unwrap();

        // A retry of one shard under a new id is idempotent.
        p.stage_shard("retry", 1, 2.0);
        p.publish_all(&NONE).unwrap();

        p.stage_shard("clash", 0, 9.0);
        let err = p.publish_all(&NONE).unwrap_err();
        let CatalogError::ClaimOverlap(o) = err else {
            panic!("expected ClaimOverlap, got {err:?}");
        };
        assert_eq!((o.part_a.as_str(), o.part_b.as_str()), ("s0", "clash"));
        assert_eq!(o.ranges_a, "chunk_ranges=[[0,1)]");

        p.stage_shard("s3", 3, 4.0);
        p.publish(&["s3"], &NONE);
        let got = p.content();
        let vals: Vec<f32> = got["grid"].0.values().map(|v| v[0]).collect();
        assert_eq!(vals, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(got["grid"].1.as_deref(), Some("K"));
        got
    });
}

#[test]
fn conflicts_with_current_follow_existing_rules() {
    everywhere(|p| {
        p.stage("p0", "t", &[1.0, 2.0], Some("K"));
        p.publish(&["p0"], &NONE);

        p.stage("same", "t", &[1.0, 2.0], Some("K"));
        p.publish(&["same"], &NONE);

        p.stage("values", "t", &[7.0, 8.0], Some("K"));
        let err = p.try_publish(&ids(&["values"]), &NONE).unwrap_err();
        assert!(matches!(err, CatalogError::ClaimOverlap(_)), "{err:?}");

        p.stage("meta", "t", &[1.0, 2.0], Some("C"));
        let err = p.try_publish(&ids(&["meta"]), &NONE).unwrap_err();
        let CatalogError::MetadataConflict(c) = err else {
            panic!("expected MetadataConflict, got {err:?}");
        };
        assert_eq!(c.source_a, "generation/2");

        p.stage("shape", "t", &[1.0, 2.0, 3.0], None);
        let err = p.try_publish(&ids(&["shape"]), &NONE).unwrap_err();
        assert!(matches!(err, CatalogError::SchemaConflict(_)), "{err:?}");
        p.content()
    });
}

#[test]
fn replace_rebuilds_one_dataset_from_new_parts() {
    everywhere(|p| {
        p.stage("keep", "keep", &[1.0], Some("m"));
        p.stage("old", "t", &[1.0, 2.0], Some("K"));
        p.publish_all(&NONE).unwrap();

        p.stage("new", "t", &[7.0, 8.0], Some("C"));
        p.publish_all(&replace("t")).unwrap();
        assert_eq!(p.content()["t"].1.as_deref(), Some("C"));

        // The superseded part, if still staged, neither conflicts nor comes back.
        p.stage("wider", "t", &[1.0, 2.0, 3.0], None);
        p.publish_all(&replace("t")).unwrap();
        p.stage("more", "more", &[0.0], None);
        // Nothing new supplies `keep`, so replacing it changes nothing.
        p.publish_all(&replace("keep")).unwrap();

        let got = p.content();
        assert_eq!(got["t"].0[&0], [1.0, 2.0, 3.0]);
        assert_eq!(got["t"].1, None);
        assert_eq!(got.len(), 3);
        got
    });
}

#[test]
fn drop_removes_a_dataset_for_good() {
    everywhere(|p| {
        p.stage("a", "a", &[1.0], Some("K"));
        p.stage("b", "b", &[2.0], Some("Pa"));
        p.publish_all(&NONE).unwrap();

        p.publish_all(&drop_ds("a")).unwrap();
        assert_eq!(p.names(), ["b"]);
        p.assert_verifies();
        let bytes = p.store().read_all(&packed_tet_key(2)).unwrap();
        assert_eq!(
            read_tet_summary_v1(&bytes).unwrap().metadata,
            units_meta("b", "Pa")
        );

        p.stage("c", "c", &[3.0], None);
        p.publish_all(&drop_ds("b")).unwrap();
        assert_eq!(p.names(), ["c"]);
        p.stage("d", "d", &[4.0], None);
        p.publish_all(&NONE).unwrap();
        assert_eq!(p.names(), ["c", "d"]);

        // A dropped name can be added again with other content.
        p.stage("a2", "a", &[5.0, 6.0], None);
        p.publish_all(&NONE).unwrap();
        p.content()
    });
}

#[test]
fn invalid_drops_are_rejected() {
    everywhere(|p| {
        p.stage("a", "a", &[1.0], None);
        assert!(p.try_publish(&ids(&["a"]), &drop_ds("a")).is_err());
        assert!(p.try_publish(&[], &NONE).is_err());
        p.publish(&["a"], &NONE);

        assert!(p.try_publish(&[], &drop_ds("typo")).is_err());
        assert!(p.try_publish(&[], &drop_ds("a")).is_err(), "would be empty");
        let both = PublishPartsOptions {
            replace: ids(&["a"]),
            drop: ids(&["a"]),
        };
        assert!(p.try_publish(&[], &both).is_err());
        p.stage("again", "a", &[1.0], None);
        assert!(p.try_publish(&ids(&["again"]), &drop_ds("a")).is_err());
        p.content()
    });
}

#[test]
fn explicit_parts_add_only_those_parts() {
    everywhere(|p| {
        p.stage("a", "a", &[1.0], None);
        p.publish(&["a"], &NONE);
        p.stage("b", "b", &[2.0], None);
        p.stage("c", "c", &[3.0], None);
        p.try_publish(&ids(&["b"]), &NONE).unwrap();
        assert_eq!(p.names(), ["a", "b"]);

        // Retrying the same explicit publish keeps the content.
        let before = p.content();
        p.try_publish(&ids(&["b"]), &NONE).unwrap();
        assert_eq!(p.content(), before);

        // `b` stays applied even though this publish does not name it.
        p.try_publish(&ids(&["c"]), &drop_ds("b")).unwrap();
        p.try_publish(&ids(&["b"]), &NONE).unwrap();
        assert_eq!(p.names(), ["a", "c"]);
        p.content()
    });
}

#[test]
fn restaging_identical_bytes_after_gc_is_a_new_part() {
    everywhere(|p| {
        p.stage("a", "a", &[1.0], None);
        p.stage("b", "b", &[2.0], None);
        p.publish_all(&NONE).unwrap();
        p.publish_all(&drop_ds("a")).unwrap();
        p.collect();
        p.stage("a", "a", &[1.0], None);
        p.publish_all(&NONE).unwrap();
        assert_eq!(p.names(), ["a", "b"]);
        p.content()
    });
}

#[test]
fn generations_without_lineage_carry_forward() {
    everywhere(|p| {
        p.stage("a", "a", &[1.0], Some("K"));
        p.stage_shard("s0", 0, 1.0);
        p.publish_all(&NONE).unwrap();
        p.strip_lineage();

        p.stage_shard("s1", 1, 2.0);
        p.publish_all(&NONE).unwrap();
        p.stage_shard("s2", 2, 3.0);
        p.publish_all(&drop_ds("a")).unwrap();
        let got = p.content();
        assert_eq!(got["grid"].0.len(), 3);
        assert_eq!(got.len(), 1);
        got
    });
}

/// Moves `CURRENT` to generation 9 just before the publisher's CAS.
struct RacingStore {
    inner: MemoryStore,
    armed: Cell<bool>,
}

impl ReadAt for RacingStore {
    fn read_at(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, CatalogError> {
        self.inner.read_at(key, offset, len)
    }
    fn object_meta(&self, key: &str) -> Result<Option<ObjectMeta>, CatalogError> {
        self.inner.object_meta(key)
    }
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, CatalogError> {
        self.inner.list_prefix(prefix)
    }
}

impl WritePart for RacingStore {
    fn create_dir_exclusive(&self, key: &str) -> Result<(), CatalogError> {
        self.inner.create_dir_exclusive(key)
    }
    fn write_part(&self, key: &str, bytes: &[u8]) -> Result<(), CatalogError> {
        self.inner.write_part(key, bytes)
    }
    fn remove_object(&self, key: &str) -> Result<(), CatalogError> {
        self.inner.remove_object(key)
    }
    fn remove_prefix(&self, prefix: &str) -> Result<(), CatalogError> {
        self.inner.remove_prefix(prefix)
    }
    fn rename_prefix(&self, from: &str, to: &str) -> Result<(), CatalogError> {
        self.inner.rename_prefix(from, to)?;
        if self.armed.get() {
            self.inner.publish_generation(9, Some(1))?;
        }
        Ok(())
    }
}

impl PublishGeneration for RacingStore {
    fn publish_generation(&self, g: u64, expected: Option<u64>) -> Result<(), CatalogError> {
        self.inner.publish_generation(g, expected)
    }
    fn current_generation(&self) -> Result<Option<u64>, CatalogError> {
        self.inner.current_generation()
    }
}

#[test]
fn store_cas_is_bound_to_the_base_generation() {
    let p = Pkg {
        dir: tempfile::tempdir().unwrap(),
        backend: Backend::Store(MemoryStore::new()),
        gc: false,
    };
    p.stage("a", "a", &[1.0], None);
    p.stage("b", "b", &[2.0], None);
    let Backend::Store(inner) = p.backend else {
        unreachable!()
    };
    let store = RacingStore {
        inner,
        armed: Cell::new(false),
    };
    publish_staged_parts(&store, 1, &ids(&["a"])).unwrap();
    let sealed = seal_staged_generation(&store, 9, &ids(&["a"])).unwrap();
    assert_eq!(sealed.lineage.unwrap().base_generation, Some(1));

    store.armed.set(true);
    let err = publish_staged_parts(&store, 2, &ids(&["b"])).unwrap_err();
    assert!(matches!(err, CatalogError::InvalidCurrent), "{err:?}");
    assert_eq!(store.current_generation().unwrap(), Some(9));
}

#[test]
fn local_publish_refuses_a_moved_base() {
    let p = Pkg {
        dir: tempfile::tempdir().unwrap(),
        backend: Backend::Store(MemoryStore::new()),
        gc: false,
    };
    p.stage("a", "a", &[1.0], None);
    let src = p.dir.path().join("src.tet");
    let pkg = TetPackage::create(p.dir.path().join("l.tet.d")).unwrap();
    for g in [1, 2] {
        pkg.begin_publish(g).unwrap();
        pkg.seal_generation(g, &src, Vec::new()).unwrap();
    }
    let err = pkg
        .publish_locked(3, Vec::new(), |dest| {
            fs::write(dest, fs::read(&src)?)?;
            Ok(crate::catalog::PublishLineage {
                base_generation: Some(1),
                ..Default::default()
            })
        })
        .unwrap_err();
    assert!(matches!(err, CatalogError::InvalidCurrent), "{err:?}");
    assert_eq!(pkg.current().unwrap(), Some(2));
    assert!(!pkg.generation_dir(3).exists());

    // The store path reads the same lineage format from a local package.
    let store = LocalStore::new(pkg.root());
    stage_part(&store, "s", "s", &fs::read(&src).unwrap()).unwrap();
    publish_staged_parts(&store, 3, &ids(&["s"])).unwrap();
    assert!(pkg.read_manifest(3).unwrap().lineage.is_some());
}
