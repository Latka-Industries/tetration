//! Shared planning for local and object-store publish (THI-903).
//!
//! A publish starts from the `CURRENT` generation and applies the staged parts that have not
//! been published before. Dry runs and real publishes both go through [`plan_publish`].
//!
//! Rules: [`docs/writer_protocol_v2.md`](../../docs/writer_protocol_v2.md#carry-forward).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::append::{MergeSource, copy_stored_payload, merge_sources};
use super::merge_metadata::MetadataMerge;
use super::package::GenerationManifest;
use super::shard::{
    ClaimOverlap, DatasetClaim, PartMeta, PublishPartsOptions, SchemaConflict,
    overlapping_dataset_bytes_match,
};
use super::{CatalogError, DatasetRecordV1, MAX_NDIM, TetFileSummaryV1, read_tet_summary_v1};

/// What a generation was built from, stored as `MANIFEST.lineage`.
///
/// The next publish reads it to skip parts that were already applied and to apply the same
/// claim rules whether or not staging was garbage-collected.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishLineage {
    /// `CURRENT` generation this one was built on. Absent for a first publish.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_generation: Option<u64>,
    /// Parts already applied in this lineage that were still staged at publish time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub consumed_parts: Vec<ConsumedPart>,
    /// Claims behind the datasets in this generation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub claims: Vec<PublishedClaim>,
}

/// Identity of one staged part that a publish has applied.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ConsumedPart {
    pub part_id: String,
    pub writer_session_id: String,
    pub part_sha256: String,
    /// Distinguishes a part staged again with the same ids and bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staging_nonce: Option<String>,
}

/// A claim recorded for a published dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishedClaim {
    /// Part that made the claim.
    pub part_id: String,
    pub claim: DatasetClaim,
}

/// `PART_META.json` as written: [`PartMeta`] plus a per-staging nonce.
#[derive(Serialize)]
pub(crate) struct StampedPartMeta<'a> {
    #[serde(flatten)]
    meta: &'a PartMeta,
    staging_nonce: String,
}

impl<'a> StampedPartMeta<'a> {
    pub(crate) fn new(meta: &'a PartMeta) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seed = format!(
            "{nanos}-{}-{}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
            meta.writer_session_id,
            meta.part_sha256
        );
        let mut nonce = super::zone::sha256_hex(seed.as_bytes());
        nonce.truncate(32);
        Self {
            meta,
            staging_nonce: nonce,
        }
    }
}

/// Identity recorded for the part described by raw `PART_META.json` bytes.
pub(crate) fn part_identity(meta: &PartMeta, raw: &[u8]) -> ConsumedPart {
    #[derive(Deserialize)]
    struct Nonce {
        #[serde(default)]
        staging_nonce: Option<String>,
    }
    ConsumedPart {
        part_id: meta.part_id.clone(),
        writer_session_id: meta.writer_session_id.clone(),
        part_sha256: meta.part_sha256.clone(),
        staging_nonce: serde_json::from_slice::<Nonce>(raw)
            .ok()
            .and_then(|n| n.staging_nonce),
    }
}

/// One sealed staged part, independent of where it is stored.
pub(crate) struct StagedPart<'a> {
    pub(crate) meta: &'a PartMeta,
    pub(crate) identity: ConsumedPart,
    pub(crate) load: Box<dyn Fn() -> Result<Cow<'a, [u8]>, CatalogError> + 'a>,
}

/// The `CURRENT` generation a publish builds on.
pub(crate) struct BaseGeneration {
    pub(crate) generation: u64,
    pub(crate) manifest: Option<GenerationManifest>,
    pub(crate) bytes: Vec<u8>,
}

/// Checked inputs for one publish.
pub(crate) struct PublishPlan {
    pub(crate) lineage: PublishLineage,
    /// Indexes into the selected parts that this publish applies.
    fresh: Vec<usize>,
    /// `CURRENT` image and the datasets left out of it, when any of it is kept.
    base: Option<(Vec<u8>, HashSet<String>, String)>,
}

/// An empty part list is valid only for a drop-only publish.
pub(crate) fn require_parts(
    part_ids: &[String],
    options: &PublishPartsOptions,
) -> Result<(), CatalogError> {
    if part_ids.is_empty() && options.drop.is_empty() {
        return Err(CatalogError::Package(
            "publish requires a frozen part-id list",
        ));
    }
    Ok(())
}

type ChunkMap = BTreeMap<[u64; MAX_NDIM], Vec<u8>>;

struct Image<'a> {
    bytes: Cow<'a, [u8]>,
    summary: TetFileSummaryV1,
}

impl<'a> Image<'a> {
    fn parse(bytes: Cow<'a, [u8]>) -> Result<Self, CatalogError> {
        let summary = read_tet_summary_v1(&bytes)?;
        Ok(Self { bytes, summary })
    }

    fn dataset(&self, name: &str) -> Option<&DatasetRecordV1> {
        self.summary.datasets.iter().find(|d| d.name == name)
    }

    fn chunks(&self, name: &str) -> Result<Option<ChunkMap>, CatalogError> {
        let Some(id) = self.summary.datasets.iter().position(|d| d.name == name) else {
            return Ok(None);
        };
        let mut map = ChunkMap::new();
        for entry in &self.summary.chunks {
            if entry.dataset_id == id as u64 {
                map.insert(entry.chunk_index, copy_stored_payload(&self.bytes, entry)?);
            }
        }
        Ok(Some(map))
    }
}

fn full_grid_claim(ds: &DatasetRecordV1) -> DatasetClaim {
    DatasetClaim::full_grid(ds.name.clone(), ds.dtype, &ds.shape, &ds.chunk_shape)
}

fn same_geometry(ds: &DatasetRecordV1, claim: &DatasetClaim) -> bool {
    ds.dtype == claim.dtype && ds.shape == claim.shape && ds.chunk_shape == claim.chunk_shape
}

/// Claims for the datasets actually stored in `image`, using its real geometry.
fn effective_claims(meta: &PartMeta, image: &Image<'_>) -> Vec<DatasetClaim> {
    let mut out = Vec::new();
    for ds in &image.summary.datasets {
        let before = out.len();
        for claim in meta.claims.iter().filter(|c| c.name == ds.name) {
            out.push(DatasetClaim {
                dtype: ds.dtype,
                shape: ds.shape.clone(),
                chunk_shape: ds.chunk_shape.clone(),
                ..claim.clone()
            });
        }
        if out.len() == before {
            out.push(full_grid_claim(ds));
        }
    }
    out
}

fn covers(claim: &DatasetClaim, coord: &[u64; MAX_NDIM]) -> bool {
    claim.full_grid
        || claim
            .chunk_ranges
            .iter()
            .zip(coord)
            .all(|(r, &c)| r[0] <= c && c < r[1])
}

/// `true` when every chunk of `part` is in `base` unchanged.
fn contained_in(part: &ChunkMap, base: &ChunkMap) -> bool {
    part.iter().all(|(k, v)| base.get(k) == Some(v))
}

fn record_claim(claims: &mut Vec<PublishedClaim>, part_id: &str, claim: DatasetClaim) {
    if !claims.iter().any(|c| c.claim == claim) {
        claims.push(PublishedClaim {
            part_id: part_id.to_owned(),
            claim,
        });
    }
}

/// Reject differing overlaps among parts applied by the same publish.
fn reject_overlaps_among(parts: &[&StagedPart<'_>]) -> Result<(), CatalogError> {
    for (i, a) in parts.iter().enumerate() {
        for b in &parts[i + 1..] {
            for ca in &a.meta.claims {
                for cb in &b.meta.claims {
                    if !ca.overlaps(cb) {
                        continue;
                    }
                    let identical = if a.meta.part_sha256 == b.meta.part_sha256
                        && !a.meta.part_sha256.is_empty()
                    {
                        true
                    } else {
                        overlapping_dataset_bytes_match(&(a.load)()?, &(b.load)()?, &ca.name)?
                    };
                    if !identical {
                        return Err(CatalogError::ClaimOverlap(ClaimOverlap {
                            part_a: a.meta.part_id.clone(),
                            part_b: b.meta.part_id.clone(),
                            dataset: ca.name.clone(),
                            ranges_a: ca.ranges_display(),
                            ranges_b: cb.ranges_display(),
                        }));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Recover lineage for a generation sealed without it.
///
/// A staged part counts as applied when `part_ids` names it and its content is in the image.
/// Datasets with no recovered claim are full-grid when complete; sparse ones keep no claim
/// and are checked chunk by chunk.
fn legacy_lineage(
    manifest: Option<&GenerationManifest>,
    base: &Image<'_>,
    staged: &[StagedPart<'_>],
) -> Result<PublishLineage, CatalogError> {
    let mut lineage = PublishLineage::default();
    let ids: &[String] = manifest.map_or(&[], |m| m.part_ids.as_slice());
    for part in staged.iter().filter(|p| ids.contains(&p.meta.part_id)) {
        let image = Image::parse((part.load)()?)?;
        let claims = effective_claims(part.meta, &image);
        let mut applied = true;
        for claim in &claims {
            let matches = match base.dataset(&claim.name) {
                Some(ds) if same_geometry(ds, claim) => {
                    let mine = image.chunks(&claim.name)?.unwrap_or_default();
                    let theirs = base.chunks(&claim.name)?.unwrap_or_default();
                    contained_in(&mine, &theirs)
                }
                _ => false,
            };
            if !matches {
                applied = false;
                break;
            }
        }
        if applied {
            lineage.consumed_parts.push(part.identity.clone());
            for claim in claims {
                record_claim(&mut lineage.claims, &part.meta.part_id, claim);
            }
        }
    }
    for ds in &base.summary.datasets {
        if lineage.claims.iter().any(|c| c.claim.name == ds.name) {
            continue;
        }
        let present = base.chunks(&ds.name)?.map_or(0, |m| m.len() as u64);
        if present >= super::chunk_grid_plan(&ds.shape, &ds.chunk_shape, ds.dtype)?.n_chunks {
            let label = manifest.map_or_else(
                || "CURRENT".to_owned(),
                |m| format!("generation/{}", m.generation),
            );
            record_claim(&mut lineage.claims, &label, full_grid_claim(ds));
        }
    }
    Ok(lineage)
}

/// Apply decision E between one new claim and the published copy of its dataset.
fn check_against_base(
    label: &str,
    recorded: &[PublishedClaim],
    part_id: &str,
    claim: &DatasetClaim,
    mine: &ChunkMap,
    theirs: &ChunkMap,
) -> Result<(), CatalogError> {
    let overlap = |part_a: &str, ranges_a: String| {
        CatalogError::ClaimOverlap(ClaimOverlap {
            part_a: part_a.to_owned(),
            part_b: part_id.to_owned(),
            dataset: claim.name.clone(),
            ranges_a,
            ranges_b: claim.ranges_display(),
        })
    };
    let mut known = false;
    for prior in recorded.iter().filter(|c| c.claim.name == claim.name) {
        known = true;
        if !prior.claim.overlaps(claim) || mine == theirs {
            continue;
        }
        // The published image may hold other shards too, so compare with the part of it
        // that the earlier claim owned.
        let same_shard = !prior.claim.full_grid
            && mine
                .iter()
                .eq(theirs.iter().filter(|(k, _)| covers(&prior.claim, k)));
        if !same_shard {
            return Err(overlap(&prior.part_id, prior.claim.ranges_display()));
        }
    }
    if !known {
        if claim.full_grid {
            if mine != theirs {
                return Err(overlap(label, "published_chunks".to_owned()));
            }
        } else if theirs
            .iter()
            .any(|(k, v)| covers(claim, k) && mine.get(k) != Some(v))
        {
            return Err(overlap(label, "published_chunks".to_owned()));
        }
    }
    if mine
        .iter()
        .any(|(k, v)| theirs.get(k).is_some_and(|t| t != v))
    {
        return Err(CatalogError::InvalidWriteSpec(
            "duplicate dataset name across merge sources with differing bytes",
        ));
    }
    Ok(())
}

/// Check a publish of `selected` on top of `base`.
///
/// `staged` is every sealed part in staging, including those not selected.
pub(crate) fn plan_publish(
    base: Option<BaseGeneration>,
    selected: &[StagedPart<'_>],
    staged: &[StagedPart<'_>],
    options: &PublishPartsOptions,
) -> Result<PublishPlan, CatalogError> {
    let replace: HashSet<&str> = options.replace.iter().map(String::as_str).collect();
    let drop: HashSet<&str> = options.drop.iter().map(String::as_str).collect();
    if drop.iter().any(|name| replace.contains(name)) {
        return Err(CatalogError::Package(
            "a dataset cannot be both dropped and replaced",
        ));
    }
    const UNKNOWN_DROP: CatalogError =
        CatalogError::Package("cannot drop a dataset that is not in CURRENT");

    let Some(base) = base else {
        if !drop.is_empty() {
            return Err(UNKNOWN_DROP);
        }
        let parts: Vec<&StagedPart<'_>> = selected.iter().collect();
        reject_overlaps_among(&parts)?;
        let mut lineage = PublishLineage::default();
        let mut metadata = MetadataMerge::default();
        for part in selected {
            let image = Image::parse((part.load)()?)?;
            for claim in effective_claims(part.meta, &image) {
                record_claim(&mut lineage.claims, &part.meta.part_id, claim);
            }
            consume(&mut lineage, &part.identity);
            if selected.len() > 1 {
                metadata.add(
                    &part.meta.part_id,
                    &image.summary.datasets,
                    image.summary.metadata,
                )?;
            }
        }
        metadata.finish()?;
        return Ok(PublishPlan {
            lineage,
            fresh: (0..selected.len()).collect(),
            base: None,
        });
    };

    let BaseGeneration {
        generation,
        manifest,
        bytes,
    } = base;
    // Part ids cannot contain '/', so this label is unambiguous.
    let label = format!("generation/{generation}");
    let image = Image::parse(Cow::Owned(bytes))?;
    if drop.iter().any(|name| image.dataset(name).is_none()) {
        return Err(UNKNOWN_DROP);
    }

    let mut lineage = match manifest.as_ref().and_then(|m| m.lineage.clone()) {
        Some(lineage) => lineage,
        None => legacy_lineage(manifest.as_ref(), &image, staged)?,
    };
    lineage.base_generation = Some(generation);
    let live: HashSet<&ConsumedPart> = staged
        .iter()
        .map(|p| &p.identity)
        .chain(selected.iter().map(|p| &p.identity))
        .collect();
    lineage.consumed_parts.retain(|c| live.contains(c));

    let fresh: Vec<usize> = (0..selected.len())
        .filter(|&i| !lineage.consumed_parts.contains(&selected[i].identity))
        .collect();
    let parts: Vec<&StagedPart<'_>> = fresh.iter().map(|&i| &selected[i]).collect();

    let mut images = Vec::with_capacity(parts.len());
    let mut claims = Vec::with_capacity(parts.len());
    for part in &parts {
        let part_image = Image::parse((part.load)()?)?;
        claims.push(effective_claims(part.meta, &part_image));
        images.push(part_image);
    }
    let supplied: HashSet<&str> = claims.iter().flatten().map(|c| c.name.as_str()).collect();
    if drop.iter().any(|name| supplied.contains(name)) {
        return Err(CatalogError::Package(
            "cannot drop a dataset that a new part in this publish contains (use --replace to overwrite it)",
        ));
    }
    reject_overlaps_among(&parts)?;

    for claim in claims.iter().flatten() {
        let Some(prior) = image.dataset(&claim.name) else {
            continue;
        };
        if !same_geometry(prior, claim) && !replace.contains(claim.name.as_str()) {
            return Err(CatalogError::SchemaConflict(SchemaConflict {
                dataset: claim.name.clone(),
                prior_dtype: prior.dtype,
                prior_shape: prior.shape.clone(),
                new_dtype: claim.dtype,
                new_shape: claim.shape.clone(),
            }));
        }
    }

    for ((part, part_image), part_claims) in parts.iter().zip(&images).zip(&claims) {
        for claim in part_claims {
            if replace.contains(claim.name.as_str()) {
                continue;
            }
            if let (Some(mine), Some(theirs)) =
                (part_image.chunks(&claim.name)?, image.chunks(&claim.name)?)
            {
                check_against_base(
                    &label,
                    &lineage.claims,
                    &part.meta.part_id,
                    claim,
                    &mine,
                    &theirs,
                )?;
            }
        }
    }

    let removed: HashSet<String> = drop
        .iter()
        .copied()
        .chain(replace.iter().copied().filter(|n| supplied.contains(n)))
        .filter(|n| image.dataset(n).is_some())
        .map(str::to_owned)
        .collect();
    let kept: Vec<DatasetRecordV1> = image
        .summary
        .datasets
        .iter()
        .filter(|d| !removed.contains(&d.name))
        .cloned()
        .collect();
    if kept.is_empty() && parts.is_empty() {
        return Err(CatalogError::Package(
            "cannot drop every dataset: a generation needs at least one",
        ));
    }

    let rewrite = if kept.is_empty() {
        parts.len() > 1
    } else {
        !parts.is_empty() || !removed.is_empty()
    };
    if rewrite {
        let mut metadata = MetadataMerge::default();
        if !kept.is_empty() {
            metadata.add(&label, &kept, image.summary.metadata.clone())?;
        }
        for (part, part_image) in parts.iter().zip(&images) {
            metadata.add(
                &part.meta.part_id,
                &part_image.summary.datasets,
                part_image.summary.metadata.clone(),
            )?;
        }
        metadata.finish()?;
    }

    lineage
        .claims
        .retain(|c| !removed.contains(&c.claim.name) && image.dataset(&c.claim.name).is_some());
    // Datasets checked chunk by chunk stay that way.
    let unclaimed: HashSet<&str> = kept
        .iter()
        .map(|d| d.name.as_str())
        .filter(|n| !lineage.claims.iter().any(|c| c.claim.name == *n))
        .collect();
    for (part, part_claims) in parts.iter().zip(claims) {
        consume(&mut lineage, &part.identity);
        for claim in part_claims {
            if !unclaimed.contains(claim.name.as_str()) {
                record_claim(&mut lineage.claims, &part.meta.part_id, claim);
            }
        }
    }

    let base = (!kept.is_empty()).then(|| (image.bytes.into_owned(), removed, label));
    Ok(PublishPlan {
        lineage,
        fresh,
        base,
    })
}

fn consume(lineage: &mut PublishLineage, identity: &ConsumedPart) {
    if !lineage.consumed_parts.contains(identity) {
        lineage.consumed_parts.push(identity.clone());
    }
}

impl PublishPlan {
    /// Write the planned image to `dest`. `selected` must match the planned parts.
    pub(crate) fn build(
        &self,
        dest: &Path,
        selected: &[StagedPart<'_>],
    ) -> Result<(), CatalogError> {
        let parts: Vec<&StagedPart<'_>> = self.fresh.iter().map(|&i| &selected[i]).collect();
        match (&self.base, parts.as_slice()) {
            (Some((bytes, removed, _)), []) if removed.is_empty() => {
                return Ok(std::fs::write(dest, bytes)?);
            }
            (None, [only]) => return Ok(std::fs::write(dest, (only.load)()?)?),
            _ => {}
        }
        let base = self.base.iter().map(|(bytes, removed, label)| {
            Ok(MergeSource {
                label,
                bytes: Cow::Borrowed(bytes.as_slice()),
                skip: Some(removed),
            })
        });
        let rest = parts.iter().map(|part| {
            Ok(MergeSource {
                label: &part.meta.part_id,
                bytes: (part.load)()?,
                skip: None,
            })
        });
        merge_sources(dest, base.chain(rest))
    }
}
