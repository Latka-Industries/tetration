//! Stage parts and publish one generation through a [`PackageStore`](super::PackageStore).
//!
//! Same roles as local `tet ingest` / `tet publish`: N writers PUT immutable parts, one
//! committer merges them onto the current generation and flips `CURRENT` with a conditional put (THI-471). A rejected
//! CAS leaves the previous `CURRENT` and its `packed.tet` untouched. Readers who already
//! pinned that generation keep its object key.
//!
//! Cross-host election: exclusive `publishing/<G>` claim with heartbeat; a second host that
//! loses the claim does not write `CURRENT`. Stale takeover requires [`PublishOptions::force`].

use std::borrow::Cow;
use std::fs;
use std::path::PathBuf;

use sha2::{Digest, Sha256};

use crate::catalog::package::{self, GenerationManifest, PACKAGE_PROTOCOL_VERSION};
use crate::catalog::publish_plan::{
    BaseGeneration, ConsumedPart, PublishPlan, StagedPart, StampedPartMeta, part_identity,
    plan_publish, require_parts,
};
use crate::catalog::shard::{PartMeta, PublishPartsOptions, PublishValidation};
use crate::catalog::{CatalogError, DatasetClaim, read_tet_summary_v1};

use super::pin::{packed_tet_key, read_generation_manifest};
use super::publish_lock::{self, PublishOptions};
use super::{PackageStore, ReadAt, WritePart};

/// Upload one sealed layout-v1 part under `staging/<session>/`. Does not touch `CURRENT`.
///
/// `PART_META.json` is written after the part bytes (meta-last).
///
/// # Errors
///
/// Invalid ids, empty catalog, session collision, or store I/O.
pub fn stage_part(
    store: &(impl ReadAt + WritePart),
    session_id: &str,
    part_id: &str,
    tet_bytes: &[u8],
) -> Result<PartMeta, CatalogError> {
    if !package::is_safe_path_segment(session_id) {
        return Err(CatalogError::InvalidStagingSessionId);
    }
    if !package::is_safe_path_segment(part_id) {
        return Err(CatalogError::InvalidPartId);
    }
    let summary = read_tet_summary_v1(tet_bytes)?;
    if summary.datasets.is_empty() {
        return Err(CatalogError::IngestSourceEmpty);
    }
    let claims: Vec<DatasetClaim> = summary
        .datasets
        .iter()
        .map(|d| DatasetClaim::full_grid(d.name.clone(), d.dtype, &d.shape, &d.chunk_shape))
        .collect();

    let session = format!("staging/{session_id}");
    store.create_dir_exclusive(&session)?;
    let part_key = format!("{session}/part-{part_id}.tet");
    store.write_part(&part_key, tet_bytes)?;
    let stored = store.read_all(&part_key)?;
    if stored.as_slice() != tet_bytes {
        return Err(CatalogError::Package("staged part bytes mismatch"));
    }

    let meta = PartMeta {
        part_id: part_id.to_string(),
        writer_session_id: session_id.to_string(),
        protocol_version: PACKAGE_PROTOCOL_VERSION,
        sealed: true,
        part_byte_len: tet_bytes.len() as u64,
        part_sha256: sha256_hex(tet_bytes),
        claims,
    };
    let meta_bytes = serde_json::to_vec_pretty(&StampedPartMeta::new(&meta))
        .map_err(|e| CatalogError::InvalidPackageProtocol(e.to_string()))?;
    store.write_part(&format!("{session}/PART_META.json"), &meta_bytes)?;
    Ok(meta)
}

/// Merge `part_ids` onto `CURRENT` into `generations/<G>/` without flipping `CURRENT`.
///
/// Uses default [`PublishOptions`] (no force takeover).
///
/// # Errors
///
/// Missing parts, claim overlap, schema or metadata conflict, publish lock held, merge failure,
/// or store I/O.
pub fn seal_staged_generation(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
) -> Result<GenerationManifest, CatalogError> {
    seal_staged_generation_with_options(store, generation, part_ids, &PublishOptions::default())
}

/// [`seal_staged_generation`] with explicit [`PublishOptions`] (force / stale window).
///
/// # Errors
///
/// Same as [`seal_staged_generation`].
pub fn seal_staged_generation_with_options(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
    options: &PublishOptions,
) -> Result<GenerationManifest, CatalogError> {
    seal_staged_generation_with_dataset_options(
        store,
        generation,
        part_ids,
        options,
        &PublishPartsOptions::default(),
    )
}

/// [`seal_staged_generation_with_options`] that can also replace or drop datasets.
///
/// The generation carries forward the datasets of the `CURRENT` read under the claim. Pass
/// [`PublishLineage::base_generation`](crate::catalog::PublishLineage::base_generation) as
/// `expected_current` when flipping `CURRENT`.
///
/// # Errors
///
/// Same as [`seal_staged_generation`], plus invalid drop requests.
pub fn seal_staged_generation_with_dataset_options(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
    options: &PublishOptions,
    datasets: &PublishPartsOptions,
) -> Result<GenerationManifest, CatalogError> {
    let inputs = load_inputs(store, part_ids, datasets)?;
    publish_lock::begin_publish_store(store, generation, options)?;
    let lock = publish_lock::publishing_lock_key(generation);
    let result = seal_claimed(store, generation, part_ids, &inputs, datasets, &lock);
    if result.is_err() {
        let _ = store.remove_prefix(&lock);
    }
    result
}

fn seal_claimed(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
    inputs: &Inputs,
    datasets: &PublishPartsOptions,
    lock: &str,
) -> Result<GenerationManifest, CatalogError> {
    let selected = inputs.selected();
    let plan = inputs.plan(store, &selected, datasets)?;
    let tmp = TempDir::new(generation)?;
    let packed_path = tmp.0.join("packed.tet");
    plan.build(&packed_path, &selected)?;
    let embedded = crate::catalog::embed_indexes_in_tet(&packed_path, generation)?;
    let packed = fs::read(&packed_path)?;
    if store.current_generation()? != plan.lineage.base_generation {
        return Err(CatalogError::InvalidCurrent);
    }

    let manifest = GenerationManifest {
        generation,
        protocol_version: PACKAGE_PROTOCOL_VERSION,
        part_ids: part_ids.to_vec(),
        packed_byte_len: packed.len() as u64,
        packed_sha256: Some(embedded.packed_sha256),
        zone_maps: Some(crate::catalog::ZONE_MAPS_REQUIRED.to_owned()),
        zone_maps_sha256: Some(embedded.zone_maps_sha256),
        secondary_indexes: Some(embedded.secondary_index.status.to_owned()),
        secondary_indexes_sha256: embedded.secondary_index.sha256.clone(),
        semantics: None,
        semantics_sha256: None,
        lineage: Some(plan.lineage),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| CatalogError::InvalidPackageProtocol(e.to_string()))?;
    store.write_part(&format!("{lock}/packed.tet"), &packed)?;
    store.write_part(&format!("{lock}/MANIFEST.json"), &manifest_bytes)?;
    store.write_part(
        &format!("{lock}/{}", crate::catalog::ZONE_MAPS_FILE),
        &embedded.zone_maps_json,
    )?;
    if let Some(bytes) = &embedded.secondary_index.bytes {
        store.write_part(
            &format!("{lock}/{}", crate::catalog::SECONDARY_INDEX_FILE),
            bytes,
        )?;
    }
    let _ = publish_lock::touch_publish_heartbeat(store, generation);
    let _ = store.remove_object(&publish_lock::heartbeat_key(generation));
    let dest = format!("generations/{}", package::format_generation_id(generation));
    store.rename_prefix(lock, &dest)?;
    Ok(manifest)
}

/// Seal `part_ids` onto `CURRENT` as generation `G` and CAS-publish `CURRENT`.
///
/// Follows the same carry-forward and conflict rules as [`crate::catalog::publish_parts`].
/// The CAS expects the generation the build was based on. On [`CatalogError::InvalidCurrent`]
/// the previous generation's `packed.tet` is left as it was.
///
/// # Errors
///
/// Same as [`seal_staged_generation`], plus a lost conditional put.
pub fn publish_staged_parts(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
) -> Result<GenerationManifest, CatalogError> {
    publish_staged_parts_with_options(store, generation, part_ids, &PublishOptions::default())
}

/// [`publish_staged_parts`] with explicit [`PublishOptions`] (force / stale window).
///
/// # Errors
///
/// Same as [`seal_staged_generation_with_options`], plus a lost conditional put.
pub fn publish_staged_parts_with_options(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
    options: &PublishOptions,
) -> Result<GenerationManifest, CatalogError> {
    publish_staged_parts_with_dataset_options(
        store,
        generation,
        part_ids,
        options,
        &PublishPartsOptions::default(),
    )
}

/// [`publish_staged_parts_with_options`] that can also replace or drop datasets.
///
/// `part_ids` may be empty when [`PublishPartsOptions::drop`] is not.
///
/// # Errors
///
/// Same as [`seal_staged_generation_with_dataset_options`], plus a lost conditional put.
pub fn publish_staged_parts_with_dataset_options(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
    options: &PublishOptions,
    datasets: &PublishPartsOptions,
) -> Result<GenerationManifest, CatalogError> {
    let manifest = seal_staged_generation_with_dataset_options(
        store, generation, part_ids, options, datasets,
    )?;
    let expected = manifest.lineage.as_ref().and_then(|l| l.base_generation);
    store.publish_generation(generation, expected)?;
    Ok(manifest)
}

/// Run the checks of [`publish_staged_parts_with_dataset_options`] without claiming,
/// sealing, or flipping `CURRENT`.
///
/// # Errors
///
/// Missing parts, claim overlap, schema or metadata conflict, invalid drop requests, or
/// store I/O.
pub fn dry_run_publish_staged_parts(
    store: &impl PackageStore,
    generation: u64,
    part_ids: &[String],
    datasets: &PublishPartsOptions,
) -> Result<PublishValidation, CatalogError> {
    let inputs = load_inputs(store, part_ids, datasets)?;
    inputs.plan(store, &inputs.selected(), datasets)?;
    Ok(PublishValidation {
        generation,
        part_ids: part_ids.to_vec(),
    })
}

struct Listed {
    meta: PartMeta,
    identity: ConsumedPart,
}

/// Verified selected parts plus the listing of all staged parts.
struct Inputs {
    staged: Vec<Listed>,
    selected: Vec<(usize, Vec<u8>)>,
}

impl Inputs {
    fn selected(&self) -> Vec<StagedPart<'_>> {
        self.selected
            .iter()
            .map(|(i, bytes)| StagedPart {
                meta: &self.staged[*i].meta,
                identity: self.staged[*i].identity.clone(),
                load: Box::new(move || Ok(Cow::Borrowed(bytes.as_slice()))),
            })
            .collect()
    }

    fn plan(
        &self,
        store: &impl PackageStore,
        selected: &[StagedPart<'_>],
        datasets: &PublishPartsOptions,
    ) -> Result<PublishPlan, CatalogError> {
        let Some(generation) = store.current_generation()? else {
            return plan_publish(None, selected, &[], datasets);
        };
        let key = packed_tet_key(generation);
        if store.object_meta(&key)?.is_none() {
            return Err(CatalogError::GenerationNotSealed(generation));
        }
        let base = BaseGeneration {
            generation,
            manifest: read_generation_manifest(store, generation)?,
            bytes: store.read_all(&key)?,
        };
        let staged: Vec<StagedPart<'_>> = self
            .staged
            .iter()
            .map(|listed| StagedPart {
                meta: &listed.meta,
                identity: listed.identity.clone(),
                load: Box::new(move || load_verified(store, &listed.meta).map(Cow::Owned)),
            })
            .collect();
        plan_publish(Some(base), selected, &staged, datasets)
    }
}

fn load_verified(store: &impl ReadAt, meta: &PartMeta) -> Result<Vec<u8>, CatalogError> {
    let bytes = store.read_all(&part_object_key(meta))?;
    if bytes.len() as u64 != meta.part_byte_len || sha256_hex(&bytes) != meta.part_sha256 {
        return Err(CatalogError::Package("staged part hash mismatch"));
    }
    Ok(bytes)
}

fn load_inputs(
    store: &impl ReadAt,
    part_ids: &[String],
    datasets: &PublishPartsOptions,
) -> Result<Inputs, CatalogError> {
    require_parts(part_ids, datasets)?;
    let staged = list_staged(store)?;
    let mut selected = Vec::with_capacity(part_ids.len());
    for id in part_ids {
        let Some(i) = staged.iter().position(|l| l.meta.part_id == *id) else {
            return Err(CatalogError::Package("frozen part id not found in staging"));
        };
        selected.push((i, load_verified(store, &staged[i].meta)?));
    }
    Ok(Inputs { staged, selected })
}

fn list_staged(store: &impl ReadAt) -> Result<Vec<Listed>, CatalogError> {
    let keys = store.list_prefix("staging/")?;
    let mut out: Vec<Listed> = Vec::new();
    for key in keys {
        if !key.ends_with("/PART_META.json") {
            continue;
        }
        let bytes = store.read_all(&key)?;
        let meta: PartMeta = serde_json::from_slice(&bytes)
            .map_err(|e| CatalogError::InvalidPackageProtocol(e.to_string()))?;
        if !meta.sealed {
            continue;
        }
        if out.iter().any(|l| l.meta.part_id == meta.part_id) {
            return Err(CatalogError::Package("duplicate staged part id"));
        }
        let identity = part_identity(&meta, &bytes);
        out.push(Listed { meta, identity });
    }
    Ok(out)
}

fn part_object_key(meta: &PartMeta) -> String {
    format!(
        "staging/{}/{}",
        meta.writer_session_id,
        meta.part_file_name()
    )
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(generation: u64) -> Result<Self, CatalogError> {
        // Include thread id so two committers racing the same G never share a scratch dir.
        let path = std::env::temp_dir().join(format!(
            "tetration-publish-{}-{}-{}-{:?}",
            std::process::id(),
            package::format_generation_id(generation),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
            std::thread::current().id()
        ));
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
