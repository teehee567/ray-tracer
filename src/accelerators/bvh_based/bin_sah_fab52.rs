//! `bin_sah_hq`, rebuilt for build speed.
//!
//! Same configuration, same public types, and the same result: for every
//! input the flattened nodes, the triangle order and the reported costs are
//! bit-identical to what `bin_sah_hq` produces, for any number of threads.
//! `bin_sah_hq` stays the reference for behavior; this module only changes how
//! fast the answer arrives. The tests at the end of the file and
//! `examples/bvh_fab52.rs` compare the two.
//!
//! Every decision is taken with the reference's arithmetic, operation for
//! operation, so no tolerance is involved anywhere. The time comes from:
//!
//! * **The top of the tree.** Nodes of `SCAN_PARALLEL` references or more are
//!   split by staged parallel passes (`large_split`) instead of one thread per
//!   node. The reference's swap partition has a closed form, so every
//!   reference is copied straight to its final position, and the same pass
//!   bins the references for the children's splits (`child_mappings`).
//! * **Memory.** These passes are limited by memory traffic. A `Reference`
//!   is 32 bytes, the working buffers live in the block that becomes the
//!   reordered triangle list (`TriangleBlock`), long sequential runs are
//!   written with streaming stores, and fresh memory is touched ahead of use
//!   by workers that have nothing better to do (`pretouch`).
//! * **Small nodes.** Exact sweeps sort packed keys and run on widened boxes
//!   (`build_exact_region`); binned nodes keep each reference's bin for the
//!   partition (`partition_recorded`).
//! * **Optimization and output.** Treelet passes run in parallel over
//!   subtrees and skip subtrees that an earlier pass left settled; the tree
//!   is flattened in parallel in one pass, since every node knows the size of
//!   its subtree.
//!
//! What a caller may notice besides the speed:
//!
//! * The speedup needs cores. Measured on a 12-core/24-thread machine, default
//!   settings, best of several builds: Sponza (262k triangles) about 11x,
//!   Stanford dragon (871k) about 12x. On one thread the same builds are about
//!   2.5x faster. The other presets gain less: on Sponza about 2.4x (fast),
//!   4x (spatial) and 1.7x to 2x (exhaustive).
//! * `BuildStats::reserved_working_bytes` counts the node arena and the
//!   triangle order; the reference buffers live in the block that becomes the
//!   triangle list and cost no memory of their own. The whole arena is
//!   touched, used or not.
//! * The working memory is freed on a pool thread after the build returns.
//! * The returned node list may have capacity for a few more nodes than it
//!   holds, when optimization merged leaves.
//!
//! Unsafe code is confined to: disjoint windows into shared buffers handed to
//! parallel jobs (`Shared`, `NodeCells`, `TriangleBlock::carve`), buffers
//! allocated zeroed for types where that is a valid value (`zeroed_vec`),
//! streaming stores on x86-64 (`stream_write`, a plain store elsewhere),
//! volatile writes that touch pages (`touch_pages`), the triangle list filled
//! through its spare capacity, and one float-to-integer conversion whose
//! operand is clamped first (`Mapping::index`). Each use states what it relies
//! on.

use std::{
    cmp::Ordering,
    fmt,
    marker::PhantomData,
    sync::{
        Arc, Mutex,
        atomic::{
            AtomicBool, AtomicU8, AtomicUsize,
            Ordering::{AcqRel, Relaxed},
        },
    },
    time::Instant,
};

use glam::{DVec3, Vec3, Vec3A, Vec4};
use rayon::prelude::*;
use smallvec::SmallVec;

use super::bvh::BvhNode;
use crate::accelerators::Accelerator;
use crate::{Material, Triangle};

const SHADER_MAX_DEPTH: u32 = 64;
const MAX_OBJECT_BINS: usize = 64;
const MAX_SPATIAL_BINS: usize = 256;
const MAX_TREELET: usize = 7;
const NONE: u32 = u32::MAX;
const SPLITTABLE: u32 = 1;
const LEFT: u32 = 2;
/// Nodes with at least this many references run their per-node passes
/// (bounds, binning, clipping, sorting) across Rayon chunks.
const SCAN_PARALLEL: usize = 16 * 1024;
const SCAN_CHUNK: usize = 2 * 1024;
/// Subtrees with at least this many references are optimized as two tasks.
const TREELET_PARALLEL: u32 = 1024;
/// Subtrees flattening to at most this many nodes are emitted sequentially.
const FLATTEN_PARALLEL: u32 = 1024;
/// How many jobs touch each piece of fresh memory ahead of its use: the rest
/// of the output triangle block, the flattened output, the partition scratch
/// and the node arena. First touches do not get faster with more threads, so
/// these stay small.
const PRETOUCH_JOBS: usize = 8;
const FLAT_PRETOUCH_JOBS: usize = 4;
const SCRATCH_PRETOUCH_JOBS: usize = 2;
const ARENA_PRETOUCH_JOBS: usize = 4;
/// Distance between the writes that touch memory (at most one page).
const PAGE_BYTES: usize = 4096;
// The scratch carved out of the output block must fit and be aligned in it.
const SCRATCH_BYTES_PER_REF: usize = 2 * std::mem::size_of::<Reference>() + 4 + 2 * 3;
const _: () = assert!(std::mem::size_of::<Triangle>() >= SCRATCH_BYTES_PER_REF);
const _: () = assert!(std::mem::align_of::<Triangle>() >= std::mem::align_of::<Reference>());

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SplitPolicy {
    Object,
    /// `alpha`: overlap half-area / root half-area threshold, in [0, 1].
    /// `budget`: maximum EXTRA references / input count, in [0, 4].
    Spatial {
        alpha: f32,
        budget: f32,
    },
}

impl SplitPolicy {
    pub fn spatial() -> Self {
        Self::Spatial {
            alpha: 1e-5,
            budget: 0.5,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BinSah {
    pub policy: SplitPolicy,
    pub traversal_cost: f32,
    pub intersect_cost: f32,
    /// Stop splitting ranges this small (at least one).
    pub min_leaf: u32,
    /// Hard leaf bound, including after topology optimization.
    pub max_leaf: u32,
    /// 2..=64 object bins per axis.
    pub object_bins: usize,
    /// 2..=256 spatial bins per axis.
    pub spatial_bins: usize,
    /// At or below this size, test all sorted object-split positions.
    /// Zero disables exact sweeps; usize::MAX enables them everywhere.
    pub exact_threshold: usize,
    /// Zero disables treelet optimization and its associated leaf collapse.
    pub optimization_passes: u32,
    /// 2..=7 frontier subtrees in a local exhaustive topology search.
    pub treelet_size: usize,
    /// Optional global subtree-move passes after treelets; zero disables them.
    pub reinsertion_passes: u32,
    /// Maximum insertion-search nodes visited per source subtree per pass.
    /// Zero disables reinsertion. Larger limits trade build time for search.
    pub reinsertion_search_budget: usize,
    /// 0..=64; root has depth zero. Infeasible input/configuration is an error.
    pub max_depth: u32,
    /// At least two references; smaller subtrees recurse sequentially.
    pub parallel_threshold: usize,
}

impl Default for BinSah {
    fn default() -> Self {
        Self {
            policy: SplitPolicy::Object,
            traversal_cost: 1.0,
            intersect_cost: 1.0,
            min_leaf: 1,
            max_leaf: 8,
            object_bins: 32,
            spatial_bins: 32,
            exact_threshold: 64,
            optimization_passes: 2,
            treelet_size: 7,
            reinsertion_passes: 0,
            reinsertion_search_budget: 256,
            max_depth: SHADER_MAX_DEPTH,
            parallel_threshold: 8 * 1024,
        }
    }
}

impl BinSah {
    /// Lower build latency; still uses all-axis SAH and the checked pipeline.
    pub fn fast() -> Self {
        Self {
            exact_threshold: 16,
            optimization_passes: 0,
            ..Self::default()
        }
    }

    /// Quality-oriented SBVH with a 50% maximum reference overhead.
    pub fn spatial() -> Self {
        Self {
            policy: SplitPolicy::spatial(),
            ..Self::default()
        }
    }

    /// Expensive offline preset: full object sweeps, 256 spatial bins, no
    /// overlap threshold, up to 100% extra references, four treelet passes,
    /// and a global subtree-reinsertion pass (512 search visits per source).
    /// This broadens the search; it is not a universal speed/quality guarantee.
    pub fn exhaustive() -> Self {
        Self {
            policy: SplitPolicy::Spatial {
                alpha: 0.0,
                budget: 1.0,
            },
            object_bins: 64,
            spatial_bins: 256,
            exact_threshold: usize::MAX,
            optimization_passes: 4,
            reinsertion_passes: 1,
            reinsertion_search_budget: 512,
            ..Self::default()
        }
    }

    /// Matches the original builder's convenience API. Without material data
    /// spatial duplication is conservatively disabled. Panics on invalid input.
    pub fn build_with_stats(&self, triangles: &mut Vec<Triangle>) -> (Vec<BvhNode>, BuildStats) {
        self.build_impl(triangles, None)
            .unwrap_or_else(|e| panic!("bin_sah_fab52: {e}"))
    }

    /// Checked material-aware entry point. Errors leave the input unchanged.
    pub fn try_build_with_stats(
        &self,
        triangles: &mut Vec<Triangle>,
        materials: &[Material],
    ) -> Result<(Vec<BvhNode>, BuildStats), BuildError> {
        self.build_impl(triangles, Some(materials))
    }

    fn validate(&self, count: usize) -> Result<(), BuildError> {
        if !self.traversal_cost.is_finite()
            || self.traversal_cost < 0.0
            || !self.intersect_cost.is_finite()
            || self.intersect_cost <= 0.0
        {
            return Err(BuildError::InvalidConfig(
                "costs must be finite; traversal >= 0 and intersection > 0",
            ));
        }
        if self.min_leaf == 0
            || self.min_leaf > self.max_leaf
            || !(2..=MAX_OBJECT_BINS).contains(&self.object_bins)
            || !(2..=MAX_SPATIAL_BINS).contains(&self.spatial_bins)
            || !(2..=MAX_TREELET).contains(&self.treelet_size)
            || self.max_depth > SHADER_MAX_DEPTH
            || self.parallel_threshold < 2
        {
            return Err(BuildError::InvalidConfig(
                "invalid leaf, bin, treelet, depth or parallelism limits",
            ));
        }
        if let SplitPolicy::Spatial { alpha, budget } = self.policy {
            if !alpha.is_finite()
                || !(0.0..=1.0).contains(&alpha)
                || !budget.is_finite()
                || !(0.0..=4.0).contains(&budget)
            {
                return Err(BuildError::InvalidConfig(
                    "spatial alpha must be in [0,1] and extra-reference budget in [0,4]",
                ));
            }
        }
        if count == 0 {
            return Err(BuildError::EmptyInput);
        }
        if count > self.leaf_capacity(self.max_depth) {
            return Err(BuildError::InvalidConfig(
                "max_depth and max_leaf cannot accommodate the input",
            ));
        }
        Ok(())
    }

    fn leaf_capacity(&self, levels: u32) -> usize {
        (self.max_leaf as usize)
            .checked_mul(1usize.checked_shl(levels).unwrap_or(usize::MAX))
            .unwrap_or(usize::MAX)
    }

    fn build_impl(
        &self,
        triangles: &mut Vec<Triangle>,
        materials: Option<&[Material]>,
    ) -> Result<(Vec<BvhNode>, BuildStats), BuildError> {
        // Run the whole build on a pool thread, so that moving from one
        // parallel phase to the next never hands work across threads.
        rayon::scope(|_| self.build_on_worker(triangles, materials))
    }

    fn build_on_worker(
        &self,
        triangles: &mut Vec<Triangle>,
        materials: Option<&[Material]>,
    ) -> Result<(Vec<BvhNode>, BuildStats), BuildError> {
        let start = Instant::now();
        self.validate(triangles.len())?;
        if triangles.len() > (u32::MAX as usize).div_ceil(2) {
            return Err(BuildError::IndexOverflow);
        }
        let original_count = triangles.len();
        // Spatial splitting needs at least one primitive that may be duplicated.
        // Knowing that first sizes the reference buffer once.
        let budget = match (self.policy, materials) {
            (SplitPolicy::Spatial { budget, .. }, Some(materials))
                if triangles.par_iter().any(|t| splittable(t, materials)) =>
            {
                (original_count as f64 * budget as f64).floor() as usize
            }
            _ => 0,
        };
        let capacity = original_count
            .checked_add(budget)
            .ok_or(BuildError::IndexOverflow)?;
        // The reordered triangle buffer is the build's largest allocation, and
        // memory is slow to touch for the first time. Until the triangles are
        // written at the very end it holds the reference buffers and the
        // partition scratch, so those cost no pages of their own.
        let block = TriangleBlock::new(capacity);
        let partitioned = original_count >= SCAN_PARALLEL && original_count > self.exact_threshold;
        let scratch_len = if partitioned { capacity } else { 0 };
        let ref_bytes = capacity * std::mem::size_of::<Reference>();
        // SAFETY: the five ranges are disjoint, inside the block (see
        // `SCRATCH_BYTES_PER_REF`) and aligned for their types; all-zero bytes
        // are valid values of each element type.
        type Ids = [u8; 3];
        let (refs, alt, perm, bin, alt_bin): (&mut [Reference], &mut [Reference], &mut [u32], &mut [Ids], &mut [Ids]) = unsafe {
            (
                block.carve(0, capacity),
                block.carve(ref_bytes, scratch_len),
                block.carve(2 * ref_bytes, scratch_len),
                block.carve(2 * ref_bytes + 4 * capacity, scratch_len),
                block.carve(2 * ref_bytes + 7 * capacity, scratch_len),
            )
        };
        let scratch_bytes = if partitioned { capacity * SCRATCH_BYTES_PER_REF } else { ref_bytes };
        // SAFETY: the rest of the block, disjoint from the ranges above.
        let untouched: &mut [u8] = unsafe { block.carve(scratch_bytes, block.bytes() - scratch_bytes) };
        // One parallel pass builds the references and the root extent. The rare failure path rescans in index order so
        // the reported error does not depend on scheduling.
        let failed = AtomicBool::new(false);
        let node_capacity = capacity
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(BuildError::IndexOverflow)?;
        // SAFETY: an all-zero `Node` is a valid value. Every node is written
        // before it is read, so the fill value is never observed.
        let mut arena: Vec<Node> = unsafe { zeroed_vec(node_capacity) };
        let root_extent = rayon::scope(|scope| {
            // The first write to a page of fresh memory is slow, and many
            // threads doing it at once only get in each other's way. Building
            // the references is limited by memory traffic, not by cores, so a
            // few workers touch the partition scratch and the node arena
            // meanwhile; the tree build then finds its memory ready.
            pretouch(scope, &mut *alt, SCRATCH_PRETOUCH_JOBS);
            pretouch(scope, &mut *perm, 1);
            pretouch(scope, &mut *bin, 1);
            pretouch(scope, &mut *alt_bin, 1);
            pretouch(scope, &mut arena, ARENA_PRETOUCH_JOBS);
            refs[..original_count]
            .par_chunks_mut(SCAN_CHUNK)
            .zip(triangles.par_chunks(SCAN_CHUNK))
            .enumerate()
            .map(|(chunk, (refs, triangles))| {
                let base = chunk * SCAN_CHUNK;
                let mut extent = Extent::EMPTY;
                for (i, (slot, triangle)) in refs.iter_mut().zip(triangles).enumerate() {
                    match reference_from_triangle(base + i, triangle, materials) {
                        Ok(r) => {
                            // SAFETY: a plain store to an exclusive slot.
                            unsafe { stream_write(slot, &r) };
                            extent = extent.push(&r);
                        }
                        Err(_) => failed.store(true, Relaxed),
                    }
                }
                stream_end();
                extent
            })
            .reduce(|| Extent::EMPTY, Extent::merge)
        });
        if failed.load(Relaxed) {
            for (id, triangle) in triangles.iter().enumerate() {
                reference_from_triangle(id, triangle, materials)?;
            }
        }
        let root_bounds = root_extent.bounds;
        let ctx = Context {
            cfg: self,
            triangles,
            root_area: root_bounds.area(),
        };
        let pipeline = Pipeline {
            ctx: &ctx,
            refs: [Shared::new(&mut *refs), Shared::new(alt)],
            perm: Shared::new(perm),
            bin: [Shared::new(bin), Shared::new(alt_bin)],
            clean_bins: Mutex::new(Vec::new()),
            partitioned,
            pass_jobs: 4 * rayon::current_num_threads(),
            pending: Mutex::new(Vec::new()),
        };
        // Workers that have nothing to do while the top of the tree is being
        // split touch the part of the block the scratch does not cover.
        rayon::scope(|scope| {
            pretouch(scope, untouched, PRETOUCH_JOBS);
            start_subtree(
                &pipeline,
                scope,
                Subtree {
                    nodes: &mut arena,
                    node_base: 0,
                    start: 0,
                    capacity,
                    count: original_count,
                    depth: 0,
                    side: 0,
                    extent: Some(root_extent),
                    bins: None,
                },
            )
        });
        // Children before parents.
        let mut pending = pipeline.pending.into_inner().unwrap();
        pending.sort_unstable_by(|a, b| b.cmp(a));
        for (_, node) in pending {
            finish_interior(self, &mut arena, node);
        }
        let before = normalized_cost(arena[0].cost, root_bounds.area());
        let mut optimized_treelets = 0u32;
        let mut reinserted_subtrees = 0u32;
        let mut buffers = FlatBuffers::new(&arena[0]);
        rayon::scope(|scope| {
            if self.optimization_passes > 0 || self.reinsertion_passes > 0 {
                buffers.pretouch(scope);
            }
            for pass in 0..self.optimization_passes {
                let changes = optimize_pass(self, &mut arena, pass > 0);
                optimized_treelets = optimized_treelets.saturating_add(changes);
                if changes == 0 {
                    break;
                }
            }
            reinserted_subtrees = optimize_reinsertions(
                self,
                &mut arena,
                self.reinsertion_passes,
                self.reinsertion_search_budget,
            );
            if reinserted_subtrees > 0 && self.optimization_passes > 0 {
                optimized_treelets =
                    optimized_treelets.saturating_add(optimize_pass(self, &mut arena, false));
            }
        });
        let (nodes, order, mut stats) = flatten(self, &arena, refs, buffers);
        stats.sah_cost_before_optimization = before;
        stats.optimized_treelets = optimized_treelets;
        stats.reinserted_subtrees = reinserted_subtrees;
        stats.input_primitives = original_count as u32;
        stats.duplicated_refs = (order.len() - original_count) as u32;
        stats.reference_budget = budget as u32;
        // The references and the partition scratch live in the output block.
        stats.reserved_working_bytes = (arena.len() * std::mem::size_of::<Node>()
            + order.len() * std::mem::size_of::<u32>()) as u64;
        // Finish the new buffer before committing the replacement.
        let mut reordered = block.into_vec();
        reordered.spare_capacity_mut()[..order.len()]
            .par_chunks_mut(SCAN_CHUNK)
            .zip(order.par_chunks(SCAN_CHUNK))
            .for_each(|(slots, ids)| {
                for (slot, &id) in slots.iter_mut().zip(ids) {
                    // SAFETY: a plain store to an exclusive slot.
                    unsafe { stream_write(slot.as_mut_ptr(), &triangles[id as usize]) };
                }
                stream_end();
            });
        // SAFETY: the loop above initialized exactly these elements.
        unsafe { reordered.set_len(order.len()) };
        let replaced = std::mem::replace(triangles, reordered);
        // Returning this much memory to the system takes a while; the caller
        // need not wait for it.
        rayon::spawn(move || drop((replaced, arena, order)));
        stats.build_seconds = start.elapsed().as_secs_f64();
        Ok((nodes, stats))
    }
}

impl Accelerator for BinSah {
    fn build(&self, triangles: &mut Vec<Triangle>, materials: &mut Vec<Material>) -> Vec<BvhNode> {
        let (nodes, stats) = self
            .try_build_with_stats(triangles, materials)
            .unwrap_or_else(|e| panic!("bin_sah_fab52: {e}"));
        log::debug!("bin_sah_fab52 build: {stats:?}");
        nodes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildError {
    EmptyInput,
    InvalidConfig(&'static str),
    InvalidPrimitive { index: usize, reason: &'static str },
    InvalidMaterial { primitive: usize, material: u32 },
    IndexOverflow,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => {
                f.write_str("the current GPU traversal cannot represent an empty BVH")
            }
            Self::InvalidConfig(reason) => write!(f, "invalid configuration: {reason}"),
            Self::InvalidPrimitive { index, reason } => {
                write!(f, "invalid primitive {index}: {reason}")
            }
            Self::InvalidMaterial {
                primitive,
                material,
            } => write!(
                f,
                "primitive {primitive} refers to missing material {material}"
            ),
            Self::IndexOverflow => f.write_str("reference/node capacity exceeds u32 indexing"),
        }
    }
}

impl std::error::Error for BuildError {}

#[derive(Clone, Copy, Debug, Default)]
pub struct BuildStats {
    /// Root-area-normalized scalar SAH; zero for wholly zero-area geometry.
    pub sah_cost: f64,
    pub sah_cost_before_optimization: f64,
    pub node_count: u32,
    pub leaf_count: u32,
    pub max_depth: u32,
    pub max_leaf_size: u32,
    pub avg_leaf_size: f32,
    pub input_primitives: u32,
    pub duplicated_refs: u32,
    pub reference_budget: u32,
    /// Accepted treelet changes and leaf collapses, across all passes.
    pub optimized_treelets: u32,
    pub reinserted_subtrees: u32,
    /// Reserved arena + reference buffer only, not total/peak process memory.
    pub reserved_working_bytes: u64,
    pub build_seconds: f64,
}

#[derive(Clone, Copy, Debug)]
struct Bounds {
    min: Vec3A,
    max: Vec3A,
}

impl Bounds {
    const EMPTY: Self = Self {
        min: Vec3A::INFINITY,
        max: Vec3A::NEG_INFINITY,
    };

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn intersection(self, other: Self) -> Self {
        Self {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }

    #[inline]
    fn empty(self) -> bool {
        self.min.cmpgt(self.max).any()
    }

    #[inline]
    fn area(self) -> f64 {
        if self.empty() {
            return 0.0;
        }
        let x = self.max.x as f64 - self.min.x as f64;
        let y = self.max.y as f64 - self.min.y as f64;
        let z = self.max.z as f64 - self.min.z as f64;
        x * y + y * z + z * x
    }

    #[inline]
    fn center(self, axis: usize) -> f64 {
        (self.min[axis] as f64 + self.max[axis] as f64) * 0.5
    }

    /// `center` for all three axes at once (same arithmetic per lane).
    #[inline]
    fn center3(self) -> DVec3 {
        (self.min.as_dvec3() + self.max.as_dvec3()) * 0.5
    }
}

/// A primitive, or a fragment of one, with its box.
///
/// The top of the tree is built by passes that move every reference, and
/// those are limited by memory traffic, so a reference is kept to 32 bytes:
/// the fourth lane of each corner, which a box does not use, carries the
/// primitive id and the flags. They are stored as small whole numbers, which
/// every `f32` operation leaves alone and none is slowed down by.
#[derive(Clone, Copy)]
#[repr(C)]
struct Reference {
    /// The lower corner, and the low half of the id.
    lo: Vec4,
    /// The upper corner, and the high half of the id below the flags.
    hi: Vec4,
}

// Sixteen bits of id and the flags must be exact in an `f32`.
const _: () = assert!(SPLITTABLE | LEFT < 1 << 8);

impl Reference {
    const EMPTY: Self = Self {
        lo: Vec4::new(f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0),
        hi: Vec4::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0),
    };

    #[inline(always)]
    fn new(bounds: Bounds, id: u32, flags: u32) -> Self {
        Self {
            lo: bounds.min.extend((id & 0xFFFF) as f32),
            hi: bounds.max.extend(((id >> 16) | (flags << 16)) as f32),
        }
    }

    #[inline(always)]
    fn bounds(&self) -> Bounds {
        Bounds {
            min: Vec3A::from_vec4(self.lo),
            max: Vec3A::from_vec4(self.hi),
        }
    }

    #[inline(always)]
    fn id(&self) -> u32 {
        self.lo.w as u32 | (self.hi.w as u32 & 0xFFFF) << 16
    }

    #[inline(always)]
    fn flags(&self) -> u32 {
        self.hi.w as u32 >> 16
    }
}

/// Whether spatial splits may duplicate this primitive: a plain triangle whose
/// material is neither emissive nor transmissive.
fn splittable(t: &Triangle, materials: &[Material]) -> bool {
    t.is_sphere.0 == 0
        && materials.get(t.material_index.0 as usize).is_some_and(|material| {
            material.emission.0 == Vec3::ZERO
                && material.emission_tex.0 == u32::MAX
                && material.spec_trans.0 == 0.0
        })
}

/// A vector of `len` all-zero elements. The allocator hands such memory out
/// lazily, so whatever a build never touches costs nothing.
///
/// One zeroed allocation with the layout of the reordered triangle vector. It
/// serves as build scratch first and becomes that vector at the end.
struct TriangleBlock {
    data: *mut Triangle,
    capacity: usize,
}

impl TriangleBlock {
    fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        let layout = std::alloc::Layout::array::<Triangle>(capacity).expect("capacity overflow");
        // SAFETY: the layout has a non-zero size.
        let data = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Triangle>();
        if data.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self { data, capacity }
    }

    fn bytes(&self) -> usize {
        self.capacity * std::mem::size_of::<Triangle>()
    }

    /// `len` elements of `T` starting `offset` bytes into the block.
    ///
    /// SAFETY: all-zero bytes must be a valid `T`, `offset` must be aligned
    /// for `T`, and ranges handed out while others are alive must not overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn carve<T: Copy>(&self, offset: usize, len: usize) -> &mut [T] {
        assert!(offset + len * std::mem::size_of::<T>() <= self.bytes());
        let start = self.data.cast::<u8>().add(offset).cast::<T>();
        assert!(start.is_aligned());
        std::slice::from_raw_parts_mut(start, len)
    }

    /// The empty triangle vector that owns the block. Borrowing rules make
    /// every carved range dead by now.
    fn into_vec(self) -> Vec<Triangle> {
        let block = std::mem::ManuallyDrop::new(self);
        // SAFETY: allocated by the global allocator with this exact layout.
        unsafe { Vec::from_raw_parts(block.data, 0, block.capacity) }
    }
}

impl Drop for TriangleBlock {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::array::<Triangle>(self.capacity).unwrap();
        // SAFETY: allocated in `new` with the same layout.
        unsafe { std::alloc::dealloc(self.data.cast(), layout) };
    }
}

/// Runs at least this long are written with `stream_write`.
const STREAM_MIN: usize = 32 * 1024;

/// Store `value` in `slot` without first loading the destination into the
/// cache. This saves a third of the memory traffic of a copy, and pays off
/// for long sequential runs that are not read back right away. The thread
/// that wrote a run must call `stream_end` before others rely on the data.
///
/// SAFETY: `slot` must be valid for a write of `T` and aligned for it.
#[inline(always)]
unsafe fn stream_write<T: Copy>(slot: *mut T, value: &T) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
        const {
            assert!(std::mem::size_of::<T>() % 16 == 0 && std::mem::align_of::<T>() % 16 == 0)
        };
        let (from, to) = ((value as *const T).cast::<__m128i>(), slot.cast::<__m128i>());
        for lane in 0..std::mem::size_of::<T>() / 16 {
            _mm_stream_si128(to.add(lane), _mm_loadu_si128(from.add(lane)));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    slot.write(*value);
}

/// Make every earlier `stream_write` of this thread visible in program order.
#[inline(always)]
fn stream_end() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of the x86-64 baseline.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
}

/// SAFETY: all-zero bytes must be a valid `T`.
unsafe fn zeroed_vec<T: Copy>(len: usize) -> Vec<T> {
    let layout = std::alloc::Layout::array::<T>(len).expect("capacity overflow");
    if layout.size() == 0 {
        return Vec::new();
    }
    let data = std::alloc::alloc_zeroed(layout).cast::<T>();
    if data.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    Vec::from_raw_parts(data, len, len)
}

fn reference_from_triangle(
    id: usize,
    t: &Triangle,
    materials: Option<&[Material]>,
) -> Result<Reference, BuildError> {
    let invalid = |reason| BuildError::InvalidPrimitive { index: id, reason };
    if t.is_sphere.0 > 1 {
        return Err(invalid("unknown primitive tag"));
    }
    if t.is_sphere.0 == 1 {
        if !t.vertices[0].0.is_finite() || !t.vertices[1].0.x.is_finite() || t.vertices[1].0.x < 0.0
        {
            return Err(invalid(
                "sphere center/radius must be finite and radius nonnegative",
            ));
        }
    } else if t.vertices.iter().any(|p| !p.0.is_finite()) {
        return Err(invalid("triangle coordinates must be finite"));
    }
    let mut bounds = Bounds {
        min: t.min_bound().into(),
        max: t.max_bound().into(),
    };
    if t.is_sphere.0 == 1 {
        let radius = t.vertices[1].0.x as f64;
        for axis in 0..3 {
            let center = t.vertices[0].0[axis] as f64;
            bounds.min[axis] = round_down(center - radius);
            bounds.max[axis] = round_up(center + radius);
        }
    }
    if !bounds.min.is_finite() || !bounds.max.is_finite() || bounds.empty() {
        return Err(invalid("bounds overflow or are inverted"));
    }
    let mut flags = 0;
    if let Some(materials) = materials {
        if materials.get(t.material_index.0 as usize).is_none() {
            return Err(BuildError::InvalidMaterial {
                primitive: id,
                material: t.material_index.0,
            });
        }
        if splittable(t, materials) {
            flags = SPLITTABLE;
        }
    }
    Ok(Reference::new(bounds, id as u32, flags))
}

fn reference_bounds(refs: &[Reference]) -> Bounds {
    refs.iter().fold(Bounds::EMPTY, |b, r| b.union(r.bounds()))
}

// One cache line per node: the optimizer touches nodes in tree order, not
// arena order, so a node straddling two lines would double its misses.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Node {
    bounds: Bounds,
    children: [u32; 2],
    first: u32,
    count: u32,
    cost: f64,
    height: u16,
    collapsed: bool,
    /// Nodes this subtree flattens to: 1 for a leaf or collapsed node.
    size: u32,
    /// Set by a treelet pass that found nothing to change in this subtree and
    /// whose decisions the depth limit could not have affected.
    settled: bool,
}

impl Node {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        children: [NONE; 2],
        first: 0,
        count: 0,
        cost: 0.0,
        height: 0,
        collapsed: false,
        size: 1,
        settled: false,
    };
    #[inline]
    fn leaf(self) -> bool {
        self.children[0] == NONE || self.collapsed
    }
}

struct Context<'a> {
    cfg: &'a BinSah,
    triangles: &'a [Triangle],
    root_area: f64,
}

#[derive(Clone, Copy)]
struct Mapping {
    min: [f64; 3],
    scale: [f64; 3],
    bins: usize,
    /// The last bin, as a float.
    limit: f64,
}

impl Mapping {
    fn centroids(refs: &[Reference], bins: usize) -> Self {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for r in refs {
            for axis in 0..3 {
                let center = r.bounds().center(axis);
                min[axis] = min[axis].min(center);
                max[axis] = max[axis].max(center);
            }
        }
        Self::new(min, max, bins)
    }

    fn new(min: [f64; 3], max: [f64; 3], bins: usize) -> Self {
        let mut scale = [0.0; 3];
        for axis in 0..3 {
            let extent = max[axis] - min[axis];
            if extent > 0.0 {
                scale[axis] = bins as f64 / extent;
            }
        }
        Self {
            min,
            scale,
            bins,
            limit: bins.saturating_sub(1) as f64,
        }
    }

    /// Whether `other` maps every value to the same bin.
    fn same(self, other: Self) -> bool {
        self.min == other.min && self.scale == other.scale && self.bins == other.bins
    }

    /// The bin of `x`: `(((x - min) * scale).max(0.0) as usize).min(bins - 1)`,
    /// computed by clamping first, which gives the same bin for every input
    /// (a NaN lands in bin 0 either way) and leaves a conversion that cannot
    /// overflow.
    #[inline]
    fn index(self, x: f64, axis: usize) -> usize {
        let t = (x - self.min[axis]) * self.scale[axis];
        let t = if t > 0.0 { t } else { 0.0 };
        let t = if t < self.limit { t } else { self.limit };
        // SAFETY: `t` is between zero and `limit`, a small whole number.
        unsafe { t.to_int_unchecked::<i32>() as usize }
    }
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Bounds,
    count: usize,
}

impl Bin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        count: 0,
    };
    fn add(&mut self, bounds: Bounds) {
        self.bounds = self.bounds.union(bounds);
        self.count += 1;
    }
}

/// Node bounds and centroid bounds gathered in one pass.
///
/// `merge` keeps the reference fold's tie rule (the later operand wins equal
/// lanes), so an in-order chunked reduction reproduces a sequential fold
/// bit for bit, including the sign of zero.
#[derive(Clone, Copy)]
struct Extent {
    bounds: Bounds,
    cmin: DVec3,
    cmax: DVec3,
}

impl Extent {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        cmin: DVec3::INFINITY,
        cmax: DVec3::NEG_INFINITY,
    };

    #[inline]
    fn push(self, r: &Reference) -> Self {
        self.push_center(r, r.bounds().center3())
    }

    /// `push` for a caller that already has `r.bounds.center3()`.
    #[inline]
    fn push_center(mut self, r: &Reference, center: DVec3) -> Self {
        self.bounds = self.bounds.union(r.bounds());
        self.cmin = self.cmin.min(center);
        self.cmax = self.cmax.max(center);
        self
    }

    #[inline]
    fn merge(self, later: Self) -> Self {
        Self {
            bounds: self.bounds.union(later.bounds),
            cmin: self.cmin.min(later.cmin),
            cmax: self.cmax.max(later.cmax),
        }
    }
}

fn scan_extent(refs: &[Reference]) -> Extent {
    if refs.len() >= SCAN_PARALLEL {
        refs.par_chunks(SCAN_CHUNK)
            .map(|chunk| chunk.iter().fold(Extent::EMPTY, Extent::push))
            .reduce(|| Extent::EMPTY, Extent::merge)
    } else {
        refs.iter().fold(Extent::EMPTY, Extent::push)
    }
}

fn scan_bounds(refs: &[Reference]) -> Bounds {
    if refs.len() >= SCAN_PARALLEL {
        refs.par_chunks(SCAN_CHUNK)
            .map(reference_bounds)
            .reduce(|| Bounds::EMPTY, Bounds::union)
    } else {
        reference_bounds(refs)
    }
}

type ObjectBins = [[Bin; MAX_OBJECT_BINS]; 3];

const EMPTY_BINS: ObjectBins = [[Bin::EMPTY; MAX_OBJECT_BINS]; 3];

#[inline]
fn fill_bins(bins: &mut ObjectBins, refs: &[Reference], mapping: Mapping) {
    for r in refs {
        let center = r.bounds().center3().to_array();
        for (axis, bins) in bins.iter_mut().enumerate() {
            bins[mapping.index(center[axis], axis)].add(r.bounds());
        }
    }
}

/// As `fill_bins`, also recording each reference's bin on every axis.
#[inline]
fn fill_bins_indexed(
    bins: &mut ObjectBins,
    refs: &[Reference],
    ids: &mut [[u8; 3]],
    mapping: Mapping,
) {
    for (r, id) in refs.iter().zip(ids) {
        let center = r.bounds().center3().to_array();
        for (axis, bins) in bins.iter_mut().enumerate() {
            let index = mapping.index(center[axis], axis);
            id[axis] = index as u8;
            bins[index].add(r.bounds());
        }
    }
}

fn merge_bins(cfg: &BinSah, into: &mut ObjectBins, from: &ObjectBins) {
    for axis in 0..3 {
        for i in 0..cfg.object_bins {
            into[axis][i].bounds = into[axis][i].bounds.union(from[axis][i].bounds);
            into[axis][i].count += from[axis][i].count;
        }
    }
}

/// A bin that also tracks the centroid range of its references. A child's
/// centroid mapping then follows from its parent's bins, so the pass that
/// moves a child's references into place can bin them for the child's split.
#[derive(Clone, Copy)]
struct TopBin {
    bounds: Bounds,
    count: usize,
    cmin: DVec3,
    cmax: DVec3,
}

impl TopBin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        count: 0,
        cmin: DVec3::INFINITY,
        cmax: DVec3::NEG_INFINITY,
    };
}

type TopBins = [[TopBin; MAX_OBJECT_BINS]; 3];

const EMPTY_TOP_BINS: TopBins = [[TopBin::EMPTY; MAX_OBJECT_BINS]; 3];

/// Add a reference with centroid `center` to its bin on every axis. Returns
/// the three bin indices.
#[inline]
fn top_bin(bins: &mut TopBins, r: &Reference, center: DVec3, mapping: Mapping) -> [u8; 3] {
    let c = center.to_array();
    let mut id = [0u8; 3];
    for axis in 0..3 {
        let index = mapping.index(c[axis], axis);
        id[axis] = index as u8;
        let bin = &mut bins[axis][index];
        bin.bounds = bin.bounds.union(r.bounds());
        bin.count += 1;
        bin.cmin = bin.cmin.min(center);
        bin.cmax = bin.cmax.max(center);
    }
    id
}

fn merge_top_bins(cfg: &BinSah, into: &mut TopBins, from: &TopBins) {
    for axis in 0..3 {
        for i in 0..cfg.object_bins {
            let (into, from) = (&mut into[axis][i], &from[axis][i]);
            into.bounds = into.bounds.union(from.bounds);
            into.count += from.count;
            into.cmin = into.cmin.min(from.cmin);
            into.cmax = into.cmax.max(from.cmax);
        }
    }
}

/// `search_bins` over the bounds and counts of `bins`.
fn search_top_bins(
    cfg: &BinSah,
    bins: &TopBins,
    total: usize,
    mapping: Mapping,
) -> Option<ObjectSplit> {
    let mut plain = EMPTY_BINS;
    for axis in 0..3 {
        for i in 0..cfg.object_bins {
            plain[axis][i] = Bin {
                bounds: bins[axis][i].bounds,
                count: bins[axis][i].count,
            };
        }
    }
    search_bins(cfg, &plain, total, mapping)
}

/// The centroid mappings of the children of a split of `bins` at `position`
/// on `axis`.
///
/// A child holds exactly the references of the bins on its side, so the
/// range of its centroids is the union of those bins' ranges. Minimum and
/// maximum are exact, so this equals what a scan of the child would find,
/// except possibly for the sign of a zero, which a mapping cannot observe.
fn child_mappings(cfg: &BinSah, bins: &TopBins, axis: usize, position: usize) -> [Mapping; 2] {
    let fold = |bins: &[TopBin]| {
        let (mut cmin, mut cmax) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
        for bin in bins {
            cmin = cmin.min(bin.cmin);
            cmax = cmax.max(bin.cmax);
        }
        Mapping::new(cmin.to_array(), cmax.to_array(), cfg.object_bins)
    };
    let (left, right) = bins[axis][..cfg.object_bins].split_at(position);
    [fold(left), fold(right)]
}

#[derive(Clone, Copy)]
struct ObjectSplit {
    axis: usize,
    position: usize,
    exact: bool,
    mapping: Mapping,
    left_count: usize,
    bounds: [Bounds; 2],
    cost: f64,
}

#[inline]
fn better_split(cost: f64, left: usize, total: usize, best: &Option<ObjectSplit>) -> bool {
    match best {
        None => true,
        Some(best) => {
            cost < best.cost
                || (cost == best.cost
                    && left.abs_diff(total - left)
                        < best.left_count.abs_diff(total - best.left_count))
        }
    }
}

/// All-axis binned SAH over `refs` using a centroid mapping computed by the
/// caller.
#[inline(never)]
fn binned_split(cfg: &BinSah, refs: &[Reference], mapping: Mapping) -> Option<ObjectSplit> {
    if refs.len() >= SCAN_PARALLEL {
        // Bin boxes only feed areas and counts, so the reduction order is free.
        let bins = refs
            .par_chunks(SCAN_CHUNK)
            .map(|chunk| {
                let mut bins = Box::new(EMPTY_BINS);
                fill_bins(&mut bins, chunk, mapping);
                bins
            })
            .reduce(
                || Box::new(EMPTY_BINS),
                |mut a, b| {
                    merge_bins(cfg, &mut a, &b);
                    a
                },
            );
        search_bins(cfg, &bins, refs.len(), mapping)
    } else {
        let mut bins = EMPTY_BINS;
        fill_bins(&mut bins, refs, mapping);
        search_bins(cfg, &bins, refs.len(), mapping)
    }
}

/// The best binned split of `total` references given their filled bins.
fn search_bins(
    cfg: &BinSah,
    bins: &ObjectBins,
    total: usize,
    mapping: Mapping,
) -> Option<ObjectSplit> {
    let mut best = None;
    let mut suffix = [Bin::EMPTY; MAX_OBJECT_BINS];
    for (axis, bins) in bins.iter().enumerate() {
        let mut right = Bin::EMPTY;
        for i in (1..cfg.object_bins).rev() {
            right.bounds = right.bounds.union(bins[i].bounds);
            right.count += bins[i].count;
            suffix[i] = right;
        }
        let mut left = Bin::EMPTY;
        for position in 1..cfg.object_bins {
            left.bounds = left.bounds.union(bins[position - 1].bounds);
            left.count += bins[position - 1].count;
            let right = suffix[position];
            if left.count == 0 || right.count == 0 {
                continue;
            }
            let cost =
                left.bounds.area() * left.count as f64 + right.bounds.area() * right.count as f64;
            if better_split(cost, left.count, total, &best) {
                best = Some(ObjectSplit {
                    axis,
                    position,
                    exact: false,
                    mapping,
                    left_count: left.count,
                    bounds: [left.bounds, right.bounds],
                    cost,
                });
            }
        }
    }
    best
}

/// Standalone object-split search over a reference slice (binned above the
/// exact threshold, full sweeps at or below it). The builder itself calls
/// `binned_split` and `exact_sweep` directly so it can reuse sorted orders.
fn find_object_split(cfg: &BinSah, refs: &[Reference]) -> Option<ObjectSplit> {
    let extent = scan_extent(refs);
    let mapping = Mapping::new(
        extent.cmin.to_array(),
        extent.cmax.to_array(),
        cfg.object_bins,
    );
    if refs.len() <= cfg.exact_threshold {
        let lists = [
            sorted_order(refs, 0),
            sorted_order(refs, 1),
            sorted_order(refs, 2),
        ];
        let best = exact_sweep(
            refs,
            [&lists[0][..], &lists[1][..], &lists[2][..]],
            &mut Vec::new(),
        )?;
        return Some(ObjectSplit {
            axis: best.axis,
            position: best.position,
            exact: true,
            mapping,
            left_count: best.position,
            bounds: sweep_bounds(refs, &lists[best.axis], best.position),
            cost: best.cost,
        });
    }
    binned_split(cfg, refs, mapping)
}

type IndexList = SmallVec<[u32; 16]>;

/// Map an f64 to an integer whose order is `f64::total_cmp`.
#[inline]
fn total_order_key(x: f64) -> i64 {
    let bits = x.to_bits() as i64;
    bits ^ ((((bits >> 63) as u64) >> 1) as i64)
}

fn bounds_order(a: &Reference, b: &Reference) -> Ordering {
    for axis in 0..3 {
        let order = a.bounds().min[axis]
            .total_cmp(&b.bounds().min[axis])
            .then(a.bounds().max[axis].total_cmp(&b.bounds().max[axis]));
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

/// One sort key per reference: its centroid along `axis`, then its primitive
/// id, then its position in the slice. The unsigned order of the keys is
/// `compare_refs` order, except between references that agree in centroid and
/// id.
#[inline]
fn order_key(r: &Reference, axis: usize, index: usize) -> u128 {
    let center = total_order_key(r.bounds().center(axis)) as u64 ^ (1 << 63);
    ((center as u128) << 64) | ((r.id() as u128) << 32) | index as u128
}

/// Write the indices of `src` in `compare_refs` order along `axis` to `list`.
fn sort_axis(src: &[Reference], axis: usize, keys: &mut Vec<u128>, list: &mut [u32]) {
    keys.clear();
    keys.extend(src.iter().enumerate().map(|(i, r)| order_key(r, axis, i)));
    let parallel = keys.len() >= SCAN_PARALLEL;
    if parallel {
        keys.par_sort_unstable();
    } else {
        keys.sort_unstable();
    }
    // Fragments of one primitive can agree in centroid and id. Their bounds
    // decide then, which the keys do not know about.
    if keys.windows(2).any(|pair| pair[0] >> 32 == pair[1] >> 32) {
        let compare = |a: &u128, b: &u128| {
            (a >> 32)
                .cmp(&(b >> 32))
                .then_with(|| bounds_order(&src[*a as u32 as usize], &src[*b as u32 as usize]))
        };
        if parallel {
            keys.par_sort_unstable_by(compare);
        } else {
            keys.sort_unstable_by(compare);
        }
    }
    for (slot, key) in list.iter_mut().zip(keys.iter()) {
        *slot = *key as u32;
    }
}

/// Indices of `src` in `compare_refs` order along `axis`.
fn sorted_order(src: &[Reference], axis: usize) -> IndexList {
    let mut list = IndexList::from_elem(0, src.len());
    sort_axis(src, axis, &mut Vec::new(), &mut list);
    list
}

/// A box as `[min, max]` in double precision. Widening is exact and keeps
/// order, so unions taken here select the same corners as unions of the
/// single-precision boxes, and `wide_area` then equals `Bounds::area`.
type Wide = [f64; 6];

const EMPTY_WIDE: Wide = [
    f64::INFINITY,
    f64::INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
];

#[inline]
fn widen(bounds: Bounds) -> Wide {
    let (lo, hi) = (bounds.min, bounds.max);
    [
        lo.x as f64,
        lo.y as f64,
        lo.z as f64,
        hi.x as f64,
        hi.y as f64,
        hi.z as f64,
    ]
}

/// `Bounds::union`, with its rule that the second operand wins a tie.
#[inline(always)]
fn wide_union(a: Wide, b: Wide) -> Wide {
    let min = |a: f64, b: f64| if a < b { a } else { b };
    let max = |a: f64, b: f64| if a > b { a } else { b };
    [
        min(a[0], b[0]),
        min(a[1], b[1]),
        min(a[2], b[2]),
        max(a[3], b[3]),
        max(a[4], b[4]),
        max(a[5], b[5]),
    ]
}

/// `Bounds::area` of a box that is known not to be empty.
#[inline(always)]
fn wide_area(b: Wide) -> f64 {
    let x = b[3] - b[0];
    let y = b[4] - b[1];
    let z = b[5] - b[2];
    x * y + y * z + z * x
}

/// `sweep_axis` over widened boxes: the best position and its cost.
#[inline]
fn sweep_axis_wide(wide: &[Wide], list: &[u32], suffix: &mut [f64]) -> (f64, usize) {
    let n = list.len();
    let mut right = EMPTY_WIDE;
    for i in (1..n).rev() {
        right = wide_union(right, wide[list[i] as usize]);
        suffix[i] = wide_area(right);
    }
    let mut left = EMPTY_WIDE;
    let (mut best_cost, mut best_position) = (f64::INFINITY, 1usize);
    for position in 1..n {
        left = wide_union(left, wide[list[position - 1] as usize]);
        let cost = wide_area(left) * position as f64 + suffix[position] * (n - position) as f64;
        let better = position == 1
            || cost < best_cost
            || (cost == best_cost
                && position.abs_diff(n - position) < best_position.abs_diff(n - best_position));
        if better {
            best_cost = cost;
            best_position = position;
        }
    }
    (best_cost, best_position)
}

/// `exact_sweep` over widened boxes, none of which may be empty.
fn exact_sweep_wide(wide: &[Wide], lists: [&[u32]; 3], suffix: &mut Vec<f64>) -> Option<SweepBest> {
    let n = lists[0].len();
    if n < 2 {
        return None;
    }
    if n == 2 {
        // One candidate per axis, the same two boxes each time: the first
        // axis wins the tie.
        let [a, b] = [0, 1].map(|i| wide_area(wide[lists[0][i] as usize]));
        return Some(SweepBest {
            cost: a * 1.0 + b * 1.0,
            axis: 0,
            position: 1,
        });
    }
    if n >= SCAN_PARALLEL {
        let run = |axis: usize| sweep_axis_wide(wide, lists[axis], &mut vec![0.0; n]);
        let (a, (b, c)) = rayon::join(|| run(0), || rayon::join(|| run(1), || run(2)));
        return best_axis([a, b, c], n);
    }
    suffix.clear();
    suffix.resize(n, 0.0);
    best_axis([0, 1, 2].map(|axis| sweep_axis_wide(wide, lists[axis], suffix)), n)
}

fn best_axis(per_axis: [(f64, usize); 3], n: usize) -> Option<SweepBest> {
    let mut best: Option<SweepBest> = None;
    for (axis, (cost, position)) in per_axis.into_iter().enumerate() {
        if sweep_better(cost, position, n, best) {
            best = Some(SweepBest {
                cost,
                axis,
                position,
            });
        }
    }
    best
}

#[derive(Clone, Copy)]
struct SweepBest {
    cost: f64,
    axis: usize,
    position: usize,
}

#[inline]
fn sweep_better(cost: f64, position: usize, total: usize, best: Option<SweepBest>) -> bool {
    match best {
        None => true,
        Some(best) => {
            cost < best.cost
                || (cost == best.cost
                    && position.abs_diff(total - position)
                        < best.position.abs_diff(total - best.position))
        }
    }
}

/// Full SAH sweep along one axis given the centroid order for that axis.
fn sweep_axis(
    src: &[Reference],
    list: &[u32],
    axis: usize,
    suffix: &mut Vec<f64>,
) -> Option<SweepBest> {
    let n = list.len();
    suffix.clear();
    suffix.resize(n, 0.0);
    let mut right = Bounds::EMPTY;
    for i in (1..n).rev() {
        right = right.union(src[list[i] as usize].bounds());
        suffix[i] = right.area();
    }
    let mut left = Bounds::EMPTY;
    let mut best: Option<SweepBest> = None;
    let mut best_cost = f64::INFINITY;
    for position in 1..n {
        left = left.union(src[list[position - 1] as usize].bounds());
        let cost = left.area() * position as f64 + suffix[position] * (n - position) as f64;
        // The first candidate is always taken; later ones need cost <= best.
        if (cost <= best_cost || best.is_none()) && sweep_better(cost, position, n, best) {
            best = Some(SweepBest {
                cost,
                axis,
                position,
            });
            best_cost = cost;
        }
    }
    best
}

/// Best split over all three axes: lowest cost, then best balance, then the
/// first candidate in (axis, position) order.
fn exact_sweep(src: &[Reference], lists: [&[u32]; 3], suffix: &mut Vec<f64>) -> Option<SweepBest> {
    let n = lists[0].len();
    let per_axis = if n >= SCAN_PARALLEL {
        let (a, (b, c)) = rayon::join(
            || sweep_axis(src, lists[0], 0, &mut Vec::new()),
            || {
                rayon::join(
                    || sweep_axis(src, lists[1], 1, &mut Vec::new()),
                    || sweep_axis(src, lists[2], 2, &mut Vec::new()),
                )
            },
        );
        [a, b, c]
    } else {
        [
            sweep_axis(src, lists[0], 0, suffix),
            sweep_axis(src, lists[1], 1, suffix),
            sweep_axis(src, lists[2], 2, suffix),
        ]
    };
    let mut best: Option<SweepBest> = None;
    for candidate in per_axis.into_iter().flatten() {
        if sweep_better(candidate.cost, candidate.position, n, best) {
            best = Some(candidate);
        }
    }
    best
}

fn sweep_bounds(src: &[Reference], list: &[u32], position: usize) -> [Bounds; 2] {
    let fold = |part: &[u32]| {
        part.iter()
            .fold(Bounds::EMPTY, |b, &i| b.union(src[i as usize].bounds()))
    };
    [fold(&list[..position]), fold(&list[position..])]
}

/// Scratch buffers reused along one sequential recursion path.
#[derive(Default)]
struct Workspace {
    suffix: Vec<f64>,
    scratch: Vec<u32>,
    gather: Vec<Reference>,
    planes: Vec<f64>,
    bins: SpatialBins,
    fragments: Vec<[Bounds; 2]>,
    out: Vec<Reference>,
    /// Storage for an exact region, taken out while the region is built.
    region: RegionStore,
    /// The bins of the references of the node being split in place.
    ids: Vec<[u8; 3]>,
}

#[derive(Default)]
struct RegionStore {
    src: Vec<Reference>,
    wide: Vec<Wide>,
    side: Vec<AtomicU8>,
    /// The three index lists, one after the other.
    lists: Vec<u32>,
    keys: Vec<u128>,
}

/// Immutable storage shared by every node of one exact-sweep region. Nodes
/// address it through index lists, so nothing moves until a leaf is written.
struct Region<'a> {
    src: &'a [Reference],
    /// The bounds of `src` widened, if every one is a proper box.
    wide: Option<&'a [Wide]>,
    /// Side marks for the stable partitions. Disjoint index sets are written
    /// by disjoint subtrees; relaxed atomics make that shared access safe.
    side: &'a [AtomicU8],
}

fn leaf_node(cfg: &BinSah, bounds: Bounds, ref_base: u32, count: usize) -> Node {
    Node {
        bounds,
        first: ref_base,
        count: count as u32,
        cost: bounds.area() * count as f64 * cfg.intersect_cost as f64,
        ..Node::EMPTY
    }
}

/// Widest-centroid-axis median split used when the SAH split cannot respect
/// the remaining depth. Returns the left count.
fn median_fallback(refs: &mut [Reference], mapping: Mapping) -> usize {
    let axis = (0..3)
        .max_by(|&a, &b| {
            // A smaller positive scale means a wider centroid interval.
            let extent = |axis: usize| {
                if mapping.scale[axis] > 0.0 {
                    1.0 / mapping.scale[axis]
                } else {
                    0.0
                }
            };
            extent(a).total_cmp(&extent(b)).then_with(|| b.cmp(&a))
        })
        .unwrap();
    let mid = refs.len() / 2;
    refs.select_nth_unstable_by(mid, |a, b| compare_refs(a, b, axis));
    mid
}

/// Whether spatial splitting may be attempted at all for this build.
#[inline]
fn spatial_alpha(ctx: &Context<'_>) -> Option<f64> {
    match ctx.cfg.policy {
        SplitPolicy::Spatial { alpha, .. } if ctx.root_area > 0.0 => Some(alpha as f64),
        _ => None,
    }
}

/// The left child's share of a node's reference capacity: its references plus
/// a proportional part of the unused duplication budget.
#[inline]
fn left_capacity(capacity: usize, total: usize, left_count: usize) -> usize {
    let remaining = capacity - total;
    left_count + ((remaining as u64 * left_count as u64) / total as u64) as usize
}

/// Copy references, in parallel when there are many.
fn copy_refs(dst: &mut [Reference], src: &[Reference]) {
    if dst.len() >= SCAN_PARALLEL {
        dst.par_chunks_mut(SCAN_CHUNK)
            .zip(src.par_chunks(SCAN_CHUNK))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    } else {
        dst.copy_from_slice(src);
    }
}

/// The spatial split for a node, if one should be attempted and wins the
/// search. On success the partitioned references are in `ws.out`.
fn spatial_candidate(
    ctx: &Context<'_>,
    refs: &[Reference],
    capacity: usize,
    bounds: Bounds,
    object: Option<ObjectSplit>,
    child_limit: usize,
    ws: &mut Workspace,
) -> Option<SpatialPartition> {
    let spare = capacity - refs.len();
    if spare == 0 {
        return None;
    }
    let alpha = spatial_alpha(ctx)?;
    let gated = object.is_some_and(|object| {
        object.bounds[0].intersection(object.bounds[1]).area() <= alpha * ctx.root_area
    });
    let any_splittable = || {
        if refs.len() >= SCAN_PARALLEL {
            refs.par_iter().any(|r| r.flags() & SPLITTABLE != 0)
        } else {
            refs.iter().any(|r| r.flags() & SPLITTABLE != 0)
        }
    };
    if gated || !any_splittable() {
        return None;
    }
    find_spatial_partition(
        ctx,
        refs,
        bounds,
        object.map(|s| s.cost),
        spare,
        child_limit,
        ws,
    )
}

/// Split a binned node in place. `node` becomes this node's leaf form; if the
/// node should stay a leaf the result is `None`. Otherwise `refs[..total]`
/// holds the left references followed by the right ones and the result is
/// `(left_count, total, bounds)`.
#[allow(clippy::too_many_arguments)]
fn split_in_place(
    ctx: &Context<'_>,
    node: &mut Node,
    refs: &mut [Reference],
    ref_base: u32,
    count: usize,
    depth: u32,
    extent: Option<Extent>,
    ws: &mut Workspace,
) -> Option<(usize, usize, Bounds)> {
    let cfg = ctx.cfg;
    let extent = extent.unwrap_or_else(|| scan_extent(&refs[..count]));
    let bounds = extent.bounds;
    *node = leaf_node(cfg, bounds, ref_base, count);
    let leaf_cost = node.cost;
    let child_limit = cfg.leaf_capacity(cfg.max_depth - depth - 1);
    let mapping = Mapping::new(
        extent.cmin.to_array(),
        extent.cmax.to_array(),
        cfg.object_bins,
    );
    // A node binned on this thread keeps its references' bins for the
    // partition.
    let recorded = count < SCAN_PARALLEL;
    let object = if recorded {
        if ws.ids.len() < count {
            ws.ids.resize(count, [0; 3]);
        }
        let mut bins = EMPTY_BINS;
        fill_bins_indexed(&mut bins, &refs[..count], &mut ws.ids[..count], mapping);
        search_bins(cfg, &bins, count, mapping)
    } else {
        binned_split(cfg, &refs[..count], mapping)
    };
    let object_cost = object.map_or(f64::INFINITY, |s| {
        s.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64
    });
    let spatial = spatial_candidate(
        ctx,
        &refs[..count],
        refs.len(),
        bounds,
        object,
        child_limit,
        ws,
    );
    if let Some(spatial) = spatial {
        let split_cost =
            spatial.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64;
        if count <= cfg.max_leaf as usize && split_cost >= leaf_cost {
            return None;
        }
        let total = ws.out.len();
        refs[..total].copy_from_slice(&ws.out);
        return Some((spatial.left_count, total, bounds));
    }
    if count <= cfg.max_leaf as usize && object_cost >= leaf_cost {
        return None;
    }
    let mid = if let Some(split) =
        object.filter(|s| s.left_count <= child_limit && count - s.left_count <= child_limit)
    {
        if recorded {
            let ids = &mut ws.ids[..count];
            partition_recorded(&mut refs[..count], ids, split.axis, split.position as u8)
        } else {
            partition(&mut refs[..count], |r| {
                split.mapping.index(r.bounds().center(split.axis), split.axis) < split.position
            })
        }
    } else {
        median_fallback(&mut refs[..count], mapping)
    };
    debug_assert!(mid > 0 && mid < count);
    Some((mid, count, bounds))
}

/// Build the subtree for `refs[..count]` in place; the rest of `refs` is this
/// subtree's duplication budget. `extent` is the node's extent when the
/// caller already knows it.
#[allow(clippy::too_many_arguments)]
fn build_subtree(
    ctx: &Context<'_>,
    nodes: &mut [Node],
    node_base: u32,
    refs: &mut [Reference],
    ref_base: u32,
    count: usize,
    depth: u32,
    extent: Option<Extent>,
    ws: &mut Workspace,
) {
    let cfg = ctx.cfg;
    if count <= cfg.min_leaf as usize || depth == cfg.max_depth {
        let bounds = extent.map_or_else(|| scan_bounds(&refs[..count]), |extent| extent.bounds);
        nodes[0] = leaf_node(cfg, bounds, ref_base, count);
        return;
    }
    if count <= cfg.exact_threshold {
        build_exact_region(ctx, nodes, node_base, refs, ref_base, count, depth, ws);
        return;
    }
    let Some((left_count, total, bounds)) = split_in_place(
        ctx,
        &mut nodes[0],
        refs,
        ref_base,
        count,
        depth,
        extent,
        ws,
    ) else {
        return;
    };
    split_and_recurse(
        ctx, nodes, node_base, refs, ref_base, count, total, left_count, depth, bounds, ws,
    );
}

/// Shared tail for nodes whose `refs[..total]` already hold the left
/// references followed by the right ones: reserve the left child's share of the
/// spare capacity, recurse, and finish the interior node.
#[allow(clippy::too_many_arguments)]
fn split_and_recurse(
    ctx: &Context<'_>,
    nodes: &mut [Node],
    node_base: u32,
    refs: &mut [Reference],
    ref_base: u32,
    count: usize,
    total: usize,
    left_count: usize,
    depth: u32,
    bounds: Bounds,
    ws: &mut Workspace,
) {
    let cfg = ctx.cfg;
    let right_count = total - left_count;
    let left_capacity = left_capacity(refs.len(), total, left_count);
    // Put the right references after the left child's reserved duplication gap.
    refs.copy_within(left_count..total, left_capacity);
    let (left_refs, right_refs) = refs.split_at_mut(left_capacity);
    let (root, children) = nodes.split_first_mut().unwrap();
    let left_node_capacity = 2 * left_capacity - 1;
    let (left_nodes, right_nodes) = children.split_at_mut(left_node_capacity);
    let left_base = node_base + 1;
    let right_base = left_base + left_node_capacity as u32;
    root.children = [left_base, right_base];
    let right_ref_base = ref_base + left_capacity as u32;
    if count >= cfg.parallel_threshold {
        rayon::join(
            || {
                build_subtree(
                    ctx,
                    left_nodes,
                    left_base,
                    left_refs,
                    ref_base,
                    left_count,
                    depth + 1,
                    None,
                    ws,
                )
            },
            || {
                build_subtree(
                    ctx,
                    right_nodes,
                    right_base,
                    right_refs,
                    right_ref_base,
                    right_count,
                    depth + 1,
                    None,
                    &mut Workspace::default(),
                )
            },
        );
    } else {
        build_subtree(
            ctx,
            left_nodes,
            left_base,
            left_refs,
            ref_base,
            left_count,
            depth + 1,
            None,
            ws,
        );
        build_subtree(
            ctx,
            right_nodes,
            right_base,
            right_refs,
            right_ref_base,
            right_count,
            depth + 1,
            None,
            ws,
        );
    }
    root.count = left_nodes[0].count + right_nodes[0].count;
    root.size = 1 + left_nodes[0].size + right_nodes[0].size;
    root.height = 1 + left_nodes[0].height.max(right_nodes[0].height);
    root.cost =
        bounds.area() * cfg.traversal_cost as f64 + left_nodes[0].cost + right_nodes[0].cost;
}

// ---------------------------------------------------------------------------
// Task-parallel top of the build.
//
// Above `parallel_threshold` the tree is built by independent jobs that never
// wait for one another: a job splits one node, hands each child to a new job
// and returns. A job that waited for its children (as `rayon::join` does)
// would run whatever other work it finds meanwhile, and the largest nodes,
// whose passes are themselves parallel, would stall behind unrelated subtrees.
// The few fields an interior node takes from its children are filled in by
// one bottom-up pass after all jobs are done.
// ---------------------------------------------------------------------------

/// A whole-build buffer whose windows are handed to different jobs at
/// different times.
///
/// The build's ownership rule: a node owns the window `[start, start +
/// capacity)` of every pipeline buffer from the moment its parent has
/// finished writing it until the node hands sub-windows to its children.
/// Windows of different live nodes are disjoint. Within a node, the stages
/// are separated by `fan_out`: every job of one stage has finished before the
/// next stage starts.
struct Shared<'s, T> {
    data: *mut T,
    len: usize,
    _buffer: PhantomData<&'s mut [T]>,
}

impl<T> Clone for Shared<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Shared<'_, T> {}

// SAFETY: `Shared` only gives out plain references, under the caller-checked
// rules of `get` and `get_mut`.
unsafe impl<T: Send + Sync> Send for Shared<'_, T> {}
unsafe impl<T: Send + Sync> Sync for Shared<'_, T> {}

impl<'s, T> Shared<'s, T> {
    fn new(buffer: &'s mut [T]) -> Self {
        Self {
            data: buffer.as_mut_ptr(),
            len: buffer.len(),
            _buffer: PhantomData,
        }
    }

    /// SAFETY: nothing may write `[start, start + len)` while the returned
    /// slice is in use.
    #[inline]
    unsafe fn get(self, start: usize, len: usize) -> &'s [T] {
        assert!(start <= self.len && len <= self.len - start);
        std::slice::from_raw_parts(self.data.add(start), len)
    }

    /// SAFETY: nothing else may read or write `[start, start + len)` while
    /// the returned slice is in use.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(self, start: usize, len: usize) -> &'s mut [T] {
        assert!(start <= self.len && len <= self.len - start);
        std::slice::from_raw_parts_mut(self.data.add(start), len)
    }
}

/// Run `work(0)`, ..., `work(jobs - 1)` as independent jobs, then call `then`
/// with their results in index order from whichever job finishes last.
/// Nothing waits.
fn fan_out<'s, R, W, C>(scope: &rayon::Scope<'s>, jobs: usize, work: W, then: C)
where
    R: Send + 's,
    W: Fn(usize) -> R + Send + Sync + 's,
    C: FnOnce(&rayon::Scope<'s>, Vec<R>) + Send + 's,
{
    struct State<R, W, C> {
        work: W,
        then: Mutex<Option<C>>,
        results: Mutex<Vec<Option<R>>>,
        remaining: AtomicUsize,
    }
    if jobs == 0 {
        then(scope, Vec::new());
        return;
    }
    let state = Arc::new(State {
        work,
        then: Mutex::new(Some(then)),
        results: Mutex::new((0..jobs).map(|_| None).collect()),
        remaining: AtomicUsize::new(jobs),
    });
    for job in 0..jobs {
        let state = Arc::clone(&state);
        scope.spawn(move |scope| {
            let result = (state.work)(job);
            state.results.lock().unwrap()[job] = Some(result);
            // The decrement orders every job's writes before the continuation.
            if state.remaining.fetch_sub(1, AcqRel) == 1 {
                let then = state.then.lock().unwrap().take().unwrap();
                let results = std::mem::take(&mut *state.results.lock().unwrap());
                then(scope, results.into_iter().map(Option::unwrap).collect());
            }
        });
    }
}

struct Pipeline<'s> {
    ctx: &'s Context<'s>,
    /// The primary reference buffer, where leaves end up, and a secondary one
    /// that large nodes partition into and out of.
    refs: [Shared<'s, Reference>; 2],
    /// Scratch for the index lists of a partition.
    perm: Shared<'s, u32>,
    /// Each reference's bin on the three axes, for both reference buffers.
    bin: [Shared<'s, [u8; 3]>; 2],
    /// Emptied bin accumulators, kept for the next pass.
    clean_bins: Mutex<Vec<Box<BinPair>>>,
    /// Whether the secondary buffers exist.
    partitioned: bool,
    /// Jobs per parallel pass over one node.
    pass_jobs: usize,
    /// `(depth, node)` of every interior node whose children were built by
    /// other jobs.
    pending: Mutex<Vec<(u32, u32)>>,
}

impl Pipeline<'_> {
    /// Chunk length and job count for a pass over `count` references.
    fn chunks(&self, count: usize) -> (usize, usize) {
        let chunk = count.div_ceil(self.pass_jobs).max(SCAN_CHUNK);
        (chunk, count.div_ceil(chunk))
    }

    /// Whether a node goes through the parallel stages.
    fn is_large(&self, count: usize, depth: u32) -> bool {
        let cfg = self.ctx.cfg;
        self.partitioned
            && count >= SCAN_PARALLEL
            && count > cfg.exact_threshold
            && count > cfg.min_leaf as usize
            && depth < cfg.max_depth
    }
}

struct Subtree<'s> {
    nodes: &'s mut [Node],
    node_base: u32,
    /// The subtree's window of the reference buffers.
    start: usize,
    capacity: usize,
    count: usize,
    depth: u32,
    /// Which reference buffer holds the references right now.
    side: usize,
    extent: Option<Extent>,
    /// The filled bins and their mapping, when the parent's partition pass
    /// binned the references; their bin ids are then in `bin[side]`.
    bins: Option<(Mapping, Box<TopBins>)>,
}

/// Start building a subtree. Returns at once; the work happens in jobs.
fn start_subtree<'s>(p: &'s Pipeline<'s>, scope: &rayon::Scope<'s>, mut t: Subtree<'s>) {
    if p.is_large(t.count, t.depth) {
        match t.bins.take() {
            Some((mapping, bins)) => large_split(p, scope, t, mapping, bins),
            None => large_scan(p, scope, t),
        }
        return;
    }
    // Everything smaller works in place in the primary buffer.
    scope.spawn(move |scope| {
        // SAFETY: the subtree owns its window of both reference buffers.
        let refs = unsafe { p.refs[0].get_mut(t.start, t.capacity) };
        if t.side == 1 {
            let source = unsafe { p.refs[1].get(t.start, t.count) };
            copy_refs(&mut refs[..t.count], source);
        }
        subtree_job(
            p,
            scope,
            t.nodes,
            t.node_base,
            refs,
            t.start as u32,
            t.count,
            t.depth,
            t.extent,
        )
    });
}

/// Split nodes in place, handing every right child to a new job, until the
/// subtree is small enough to finish sequentially.
#[allow(clippy::too_many_arguments)]
fn subtree_job<'s>(
    p: &'s Pipeline<'s>,
    scope: &rayon::Scope<'s>,
    mut nodes: &'s mut [Node],
    mut node_base: u32,
    mut refs: &'s mut [Reference],
    ref_base: u32,
    mut count: usize,
    mut depth: u32,
    mut extent: Option<Extent>,
) {
    let ctx = p.ctx;
    let cfg = ctx.cfg;
    let mut ws = Workspace::default();
    loop {
        if count < cfg.parallel_threshold
            || count <= cfg.exact_threshold
            || count <= cfg.min_leaf as usize
            || depth == cfg.max_depth
        {
            build_subtree(
                ctx, nodes, node_base, refs, ref_base, count, depth, extent, &mut ws,
            );
            return;
        }
        let (root, children) = std::mem::take(&mut nodes).split_first_mut().unwrap();
        let Some((left_count, total, _)) =
            split_in_place(ctx, root, refs, ref_base, count, depth, extent, &mut ws)
        else {
            return;
        };
        let window = std::mem::take(&mut refs);
        let left_capacity = left_capacity(window.len(), total, left_count);
        window.copy_within(left_count..total, left_capacity);
        let (left_refs, right_refs) = window.split_at_mut(left_capacity);
        let left_node_capacity = 2 * left_capacity - 1;
        let (left_nodes, right_nodes) = children.split_at_mut(left_node_capacity);
        let left_base = node_base + 1;
        let right_base = left_base + left_node_capacity as u32;
        root.children = [left_base, right_base];
        p.pending.lock().unwrap().push((depth, node_base));
        let right_ref_base = ref_base + left_capacity as u32;
        let right_count = total - left_count;
        let child_depth = depth + 1;
        scope.spawn(move |scope| {
            subtree_job(
                p,
                scope,
                right_nodes,
                right_base,
                right_refs,
                right_ref_base,
                right_count,
                child_depth,
                None,
            )
        });
        nodes = left_nodes;
        node_base = left_base;
        refs = left_refs;
        count = left_count;
        depth = child_depth;
        extent = None;
    }
}

/// First stage of a large node: its extent, unless the parent supplied it.
fn large_scan<'s>(p: &'s Pipeline<'s>, scope: &rayon::Scope<'s>, t: Subtree<'s>) {
    if t.extent.is_some() {
        large_bin(p, scope, t);
        return;
    }
    let (chunk, jobs) = p.chunks(t.count);
    let (source, start, count) = (p.refs[t.side], t.start, t.count);
    fan_out(
        scope,
        jobs,
        move |job| {
            let lo = job * chunk;
            // SAFETY: nothing writes this node's references during this stage.
            let refs = unsafe { source.get(start + lo, chunk.min(count - lo)) };
            refs.iter().fold(Extent::EMPTY, Extent::push)
        },
        move |scope, parts: Vec<Extent>| {
            // In order, so the result equals one sequential fold.
            let extent = parts.into_iter().fold(Extent::EMPTY, Extent::merge);
            large_bin(
                p,
                scope,
                Subtree {
                    extent: Some(extent),
                    ..t
                },
            );
        },
    );
}

/// Second stage, for nodes whose parent could not bin them on the way: bin
/// the references, recording each one's bins.
fn large_bin<'s>(p: &'s Pipeline<'s>, scope: &rayon::Scope<'s>, t: Subtree<'s>) {
    let extent = t.extent.unwrap();
    let mapping = Mapping::new(
        extent.cmin.to_array(),
        extent.cmax.to_array(),
        p.ctx.cfg.object_bins,
    );
    let (chunk, jobs) = p.chunks(t.count);
    let (side, start, count) = (t.side, t.start, t.count);
    let pass = Arc::new(PassBins::default());
    let jobs_pass = Arc::clone(&pass);
    fan_out(
        scope,
        jobs,
        move |job| {
            let lo = job * chunk;
            let len = chunk.min(count - lo);
            // SAFETY: the references are read-only during this stage, and
            // each job writes only its own chunk of the other buffers.
            let refs = unsafe { p.refs[side].get(start + lo, len) };
            let ids = unsafe { p.bin[side].get_mut(start + lo, len) };
            let mut bins = jobs_pass.take(p);
            for (r, id) in refs.iter().zip(ids) {
                *id = top_bin(&mut bins[0], r, r.bounds().center3(), mapping);
            }
            jobs_pass.give(bins);
        },
        move |scope, _: Vec<()>| {
            let [bins, _] = pass.finish(p, [true, false]);
            large_split(p, scope, t, mapping, bins.unwrap());
        },
    );
}

/// Touch the pages of `window` from `jobs` jobs of `scope`. The window must
/// hold only zeros that nothing has read or written yet.
fn pretouch<'s, T: Send>(scope: &rayon::Scope<'s>, window: &'s mut [T], jobs: usize) {
    let part = window.len().div_ceil(jobs).max(1);
    for part in window.chunks_mut(part) {
        scope.spawn(move |_| touch_pages(part));
    }
}

/// Write to every page of `window`, which must hold only zeros that nothing
/// has read or written yet.
fn touch_pages<T>(window: &mut [T]) {
    let len = std::mem::size_of_val(window);
    let data = window.as_mut_ptr().cast::<u8>();
    let mut offset = 0;
    while offset < len {
        // SAFETY: inside the window; a plain write the compiler may not drop.
        unsafe { std::ptr::write_volatile(data.add(offset), 0) };
        // On to the start of the next page.
        offset += PAGE_BYTES - (data as usize + offset) % PAGE_BYTES;
    }
}

/// Walks one of the two index lists of a partition from a given entry
/// downwards. A list is stored in pieces, one per chunk of the pass that built
/// it, each at the start of the part of `perm` it was built from.
struct ListCursor<'a> {
    lists: &'a [u32],
    /// Entries in the chunks before each chunk, then the total.
    before: &'a [u32],
    chunk: usize,
    /// A chunk's piece starts at `max(chunk start, floor)`.
    floor: usize,
    job: usize,
    /// Slot of the next entry, and how many entries this piece still has.
    at: usize,
    left: usize,
}

impl<'a> ListCursor<'a> {
    /// A cursor whose next entry is the `next`-th of the whole list, if any.
    fn new(
        lists: &'a [u32],
        before: &'a [u32],
        chunk: usize,
        floor: usize,
        next: Option<usize>,
    ) -> Self {
        let mut cursor = Self {
            lists,
            before,
            chunk,
            floor,
            job: 0,
            at: 0,
            left: 0,
        };
        let total = *before.last().unwrap() as usize;
        if let Some(next) = next.filter(|&next| next < total) {
            let job = before[1..].partition_point(|&end| end as usize <= next);
            let offset = next - before[job] as usize;
            cursor.job = job;
            cursor.at = (job * chunk).max(floor) + offset;
            cursor.left = offset + 1;
        }
        cursor
    }

    /// The next entry; an arbitrary index of the node once the list is used up.
    #[inline]
    fn peek(&self) -> usize {
        self.lists[self.at] as usize
    }

    /// Step past the next entry if `take` is 1, stay if it is 0.
    #[inline]
    fn advance(&mut self, take: usize) {
        debug_assert!(take <= self.left);
        self.at = self.at.wrapping_sub(take);
        self.left -= take;
        if self.left == 0 {
            if take != 0 {
                self.refill();
            }
        }
    }

    #[cold]
    fn refill(&mut self) {
        self.at = 0;
        while self.job > 0 {
            self.job -= 1;
            let entries = (self.before[self.job + 1] - self.before[self.job]) as usize;
            if entries > 0 {
                self.at = (self.job * self.chunk).max(self.floor) + entries - 1;
                self.left = entries;
                return;
            }
        }
    }
}

/// Bin accumulators for the two children of a node. Bins only feed areas,
/// counts and value ranges, so it does not matter which job fills which.
type BinPair = [TopBins; 2];

/// The accumulators of one pass. A job holds one while it runs, so a pass
/// uses no more of them than there are threads.
#[derive(Default)]
struct PassBins(Mutex<Vec<Box<BinPair>>>);

impl PassBins {
    fn take(&self, p: &Pipeline<'_>) -> Box<BinPair> {
        let held = self.0.lock().unwrap().pop();
        held.unwrap_or_else(|| {
            let clean = p.clean_bins.lock().unwrap().pop();
            clean.unwrap_or_else(|| Box::new([EMPTY_TOP_BINS; 2]))
        })
    }

    fn give(&self, bins: Box<BinPair>) {
        self.0.lock().unwrap().push(bins);
    }

    /// After the pass: the merged bins of each wanted child. The accumulators
    /// go back to the pipeline, emptied.
    fn finish(&self, p: &Pipeline<'_>, wanted: [bool; 2]) -> [Option<Box<TopBins>>; 2] {
        let cfg = p.ctx.cfg;
        let used = std::mem::take(&mut *self.0.lock().unwrap());
        let merged = [0, 1].map(|child| {
            wanted[child].then(|| {
                let mut total = Box::new(EMPTY_TOP_BINS);
                for part in &used {
                    merge_top_bins(cfg, &mut total, &part[child]);
                }
                total
            })
        });
        let mut clean = p.clean_bins.lock().unwrap();
        for mut part in used {
            for axis in part.iter_mut().flatten() {
                axis[..cfg.object_bins].fill(TopBin::EMPTY);
            }
            clean.push(part);
        }
        merged
    }
}

/// Copy the references `source[pick(0)], source[pick(1)], ...` to `len`
/// consecutive slots of the other buffer starting at `first`, folding their
/// extent in order. With `binning`, also bin them for the child's own split.
///
/// SAFETY: the caller's job must be the only one using `[first, first + len)`
/// of the target buffers, and nothing may write `source` meanwhile.
#[inline(always)]
unsafe fn gather_run(
    p: &Pipeline<'_>,
    target: usize,
    source: &[Reference],
    first: usize,
    len: usize,
    binning: Option<(Mapping, &mut TopBins)>,
    stream: bool,
    mut pick: impl FnMut(usize) -> usize,
) -> Extent {
    let slots = p.refs[target].get_mut(first, len);
    let mut extent = Extent::EMPTY;
    let Some((mapping, bins)) = binning else {
        for (k, slot) in slots.iter_mut().enumerate() {
            let r = source[pick(k)];
            *slot = r;
            extent = extent.push(&r);
        }
        return extent;
    };
    let ids = p.bin[target].get_mut(first, len);
    for (k, (slot, id)) in slots.iter_mut().zip(ids).enumerate() {
        let r = source[pick(k)];
        if stream {
            stream_write(slot, &r);
        } else {
            *slot = r;
        }
        let center = r.bounds().center3();
        extent = extent.push_center(&r, center);
        *id = top_bin(bins, &r, center, mapping);
    }
    if stream {
        stream_end();
    }
    extent
}

/// Third stage: choose the split and partition.
///
/// The reference builder partitions with a sequential swap loop:
///
/// ```text
/// while i < end { if left(refs[i]) { i += 1 } else { end -= 1; refs.swap(i, end) } }
/// ```
///
/// Its result has a closed form. Let `mid` be the number of left references,
/// the *front* the positions below `mid` and the *back* the rest. With the
/// front's right references `r1 < r2 < ... < rK` and the back's left references
/// `l1 > l2 > ... > lK` (there are equally many), and `r(K+1) = mid`:
///
/// * a left reference in the front stays where it is;
/// * the position of `rk` receives `lk`;
/// * a back position `q` receives the reference from `q + 1` if that one goes
///   right, and `r(j+1)` if `q + 1` holds `lj`;
/// * the last position receives `r1`.
///
/// So one pass over the recorded bins lists the `rk` and `lk`, and a second
/// one copies every reference straight to its final place in the other
/// buffer, in parallel, yielding both children's extents on the way, and the
/// bins of a child that is large itself.
fn large_split<'s>(
    p: &'s Pipeline<'s>,
    scope: &rayon::Scope<'s>,
    t: Subtree<'s>,
    mapping: Mapping,
    bins: Box<TopBins>,
) {
    let ctx = p.ctx;
    let cfg = ctx.cfg;
    let Subtree {
        nodes,
        node_base,
        start,
        capacity,
        count,
        depth,
        side,
        extent,
        ..
    } = t;
    let bounds = extent.unwrap().bounds;
    let (root, children) = nodes.split_first_mut().unwrap();
    *root = leaf_node(cfg, bounds, start as u32, count);
    let leaf_cost = root.cost;
    let child_limit = cfg.leaf_capacity(cfg.max_depth - depth - 1);
    let object = search_top_bins(cfg, &bins, count, mapping);
    let object_cost = object.map_or(f64::INFINITY, |s| {
        s.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64
    });
    // SAFETY (for every access below): the previous stage is over, so this job
    // is the only one touching the node's window of any buffer. `current` is
    // not used again once the window of the same buffer is borrowed mutably.
    let current = unsafe { p.refs[side].get(start, count) };
    // Bring the references to the primary buffer for the in-place paths.
    let settle = || {
        if side == 1 {
            copy_refs(unsafe { p.refs[0].get_mut(start, count) }, current);
        }
    };
    let mut ws = Workspace::default();
    let spatial = spatial_candidate(ctx, current, capacity, bounds, object, child_limit, &mut ws);
    let (left_count, total) = if let Some(spatial) = spatial {
        let split_cost =
            spatial.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64;
        if count <= cfg.max_leaf as usize && split_cost >= leaf_cost {
            settle();
            return;
        }
        // The fragments go straight to the primary buffer.
        let total = ws.out.len();
        copy_refs(unsafe { p.refs[0].get_mut(start, total) }, &ws.out);
        (spatial.left_count, total)
    } else {
        if count <= cfg.max_leaf as usize && object_cost >= leaf_cost {
            settle();
            return;
        }
        if let Some(split) =
            object.filter(|s| s.left_count <= child_limit && count - s.left_count <= child_limit)
        {
            let (axis, position) = (split.axis, split.position as u8);
            let mid = split.left_count;
            let left_capacity = left_capacity(capacity, count, mid);
            // A large child's centroid mapping, known from this node's bins.
            let child_mappings = child_mappings(cfg, &bins, axis, split.position);
            let predicted = [mid, count - mid].map(|n| p.is_large(n, depth + 1));
            let predicted = [0, 1].map(|child| predicted[child].then_some(child_mappings[child]));
            drop(bins);
            let (chunk, jobs) = p.chunks(count);
            // List the front's right references and the back's left ones.
            fan_out(
                scope,
                jobs,
                move |job| {
                    let lo = job * chunk;
                    let hi = (lo + chunk).min(count);
                    let cut = mid.clamp(lo, hi);
                    // SAFETY: the bins are read-only during this stage, and
                    // each job writes only its own chunk of `perm`.
                    let bin = unsafe { p.bin[side].get(start + lo, hi - lo) };
                    let list = unsafe { p.perm.get_mut(start + lo, hi - lo) };
                    let mut front = 0;
                    for i in lo..cut {
                        list[front] = i as u32;
                        front += (bin[i - lo][axis] >= position) as usize;
                    }
                    let (list, mut back) = (&mut list[cut - lo..], 0);
                    for i in cut..hi {
                        list[back] = i as u32;
                        back += (bin[i - lo][axis] < position) as usize;
                    }
                    [front as u32, back as u32]
                },
                move |scope, lengths: Vec<[u32; 2]>| {
                    let prefix = |list: usize| -> Vec<u32> {
                        let mut total = 0;
                        let mut before = Vec::with_capacity(lengths.len() + 1);
                        before.push(0);
                        before.extend(lengths.iter().map(|length| {
                            total += length[list];
                            total
                        }));
                        before
                    };
                    let (front_before, back_before) = (prefix(0), prefix(1));
                    let pairs = *front_before.last().unwrap() as usize;
                    debug_assert_eq!(pairs, *back_before.last().unwrap() as usize);
                    // SAFETY: the lists are complete and read-only from here on.
                    let lists = unsafe { p.perm.get(start, count) };
                    // `r1`, or `r(K+1)` when there is no pair at all.
                    let first_right = lengths
                        .iter()
                        .position(|length| length[0] > 0)
                        .map_or(mid, |job| lists[job * chunk] as usize);
                    let source = p.refs[side];
                    let target = 1 - side;
                    let pass = Arc::new(PassBins::default());
                    let jobs_pass = Arc::clone(&pass);
                    let binning = predicted.iter().any(Option::is_some);
                    // A large child reads its references back from memory
                    // anyway; a small one wants them in the cache.
                    let stream = count >= 2 * STREAM_MIN;
                    fan_out(
                        scope,
                        jobs,
                        move |job| {
                            let lo = job * chunk;
                            let hi = (lo + chunk).min(count);
                            let cut = mid.clamp(lo, hi);
                            // SAFETY: the lists, the bins and the source
                            // references are read-only during this stage, and
                            // each job writes only the target positions of its
                            // own index range.
                            let source = unsafe { source.get(start, count) };
                            let bin = unsafe { p.bin[side].get(start, count) };
                            let mut extents = [Extent::EMPTY; 2];
                            let mut bins = binning.then(|| jobs_pass.take(p));
                            if lo < cut {
                                // The k-th right reference of the front takes
                                // the k-th left reference of the back, counted
                                // from the end.
                                let rights_before = front_before[job] as usize;
                                let mut lefts = ListCursor::new(
                                    lists,
                                    &back_before,
                                    chunk,
                                    mid,
                                    pairs.checked_sub(rights_before + 1),
                                );
                                let pick = |k: usize| {
                                    let i = lo + k;
                                    let right = (bin[i][axis] >= position) as usize;
                                    let other = lefts.peek();
                                    lefts.advance(right);
                                    if right != 0 { other } else { i }
                                };
                                let binning = predicted[0].zip(bins.as_deref_mut().map(|b| &mut b[0]));
                                extents[0] = unsafe {
                                    gather_run(p, target, source, start + lo, cut - lo, binning, stream, pick)
                                };
                            }
                            if cut < hi {
                                // Left references of the back before the one
                                // under inspection, which is one position
                                // ahead of the slot being filled.
                                let mut lefts_before = back_before[job] as usize
                                    + (bin[cut][axis] < position) as usize;
                                let mut rights = ListCursor::new(
                                    lists,
                                    &front_before,
                                    chunk,
                                    0,
                                    pairs.checked_sub(lefts_before.max(1)),
                                );
                                let pick = |k: usize| {
                                    let next = cut + k + 1;
                                    if next == count {
                                        return first_right;
                                    }
                                    let left = (bin[next][axis] < position) as usize;
                                    // The lowest left reference of the back
                                    // pairs with `r(K+1)`.
                                    let other = if lefts_before == 0 {
                                        mid
                                    } else {
                                        let other = rights.peek();
                                        rights.advance(left);
                                        other
                                    };
                                    lefts_before += left;
                                    if left != 0 { other } else { next }
                                };
                                let binning = predicted[1].zip(bins.as_deref_mut().map(|b| &mut b[1]));
                                let first = start + left_capacity + (cut - mid);
                                extents[1] = unsafe {
                                    gather_run(p, target, source, first, hi - cut, binning, stream, pick)
                                };
                            }
                            if let Some(bins) = bins {
                                jobs_pass.give(bins);
                            }
                            extents
                        },
                        move |scope, parts: Vec<[Extent; 2]>| {
                            // In order, so each equals a sequential fold over
                            // the child.
                            let mut extents = [Extent::EMPTY; 2];
                            for part in parts {
                                extents[0] = extents[0].merge(part[0]);
                                extents[1] = extents[1].merge(part[1]);
                            }
                            let mut bins = pass.finish(p, predicted.map(|m| m.is_some()));
                            // The mapping a child derives from its own
                            // references always has the predicted values; were
                            // it ever not so, the child would bin again.
                            let binned = [0, 1].map(|child| {
                                let exact = Mapping::new(
                                    extents[child].cmin.to_array(),
                                    extents[child].cmax.to_array(),
                                    cfg.object_bins,
                                );
                                let same = predicted[child].is_some_and(|m| m.same(exact));
                                debug_assert!(same || predicted[child].is_none());
                                bins[child].take().filter(|_| same).map(|bins| (exact, bins))
                            });
                            start_children(
                                p,
                                scope,
                                root,
                                children,
                                node_base,
                                start,
                                capacity,
                                left_capacity,
                                mid,
                                count - mid,
                                depth,
                                target,
                                extents.map(Some),
                                binned,
                            );
                        },
                    );
                },
            );
            return;
        }
        settle();
        let mid = median_fallback(unsafe { p.refs[0].get_mut(start, count) }, mapping);
        debug_assert!(mid > 0 && mid < count);
        (mid, count)
    };
    // The primary buffer holds the left references followed by the right
    // ones: move the right ones past the left child's duplication gap.
    let left_capacity = left_capacity(capacity, total, left_count);
    unsafe { p.refs[0].get_mut(start, capacity) }.copy_within(left_count..total, left_capacity);
    start_children(
        p,
        scope,
        root,
        children,
        node_base,
        start,
        capacity,
        left_capacity,
        left_count,
        total - left_count,
        depth,
        0,
        [None, None],
        [None, None],
    );
}

/// Make `root` an interior node and start both children, whose references
/// are in place in buffer `side`.
#[allow(clippy::too_many_arguments)]
fn start_children<'s>(
    p: &'s Pipeline<'s>,
    scope: &rayon::Scope<'s>,
    root: &'s mut Node,
    children: &'s mut [Node],
    node_base: u32,
    start: usize,
    capacity: usize,
    left_capacity: usize,
    left_count: usize,
    right_count: usize,
    depth: u32,
    side: usize,
    extents: [Option<Extent>; 2],
    bins: [Option<(Mapping, Box<TopBins>)>; 2],
) {
    let left_node_capacity = 2 * left_capacity - 1;
    let (left_nodes, right_nodes) = children.split_at_mut(left_node_capacity);
    let left_base = node_base + 1;
    let right_base = left_base + left_node_capacity as u32;
    root.children = [left_base, right_base];
    p.pending.lock().unwrap().push((depth, node_base));
    let [left_bins, right_bins] = bins;
    start_subtree(
        p,
        scope,
        Subtree {
            nodes: right_nodes,
            node_base: right_base,
            start: start + left_capacity,
            capacity: capacity - left_capacity,
            count: right_count,
            depth: depth + 1,
            side,
            extent: extents[1],
            bins: right_bins,
        },
    );
    start_subtree(
        p,
        scope,
        Subtree {
            nodes: left_nodes,
            node_base: left_base,
            start,
            capacity: left_capacity,
            count: left_count,
            depth: depth + 1,
            side,
            extent: extents[0],
            bins: left_bins,
        },
    );
}

/// Fill in what an interior node takes from its finished children.
fn finish_interior(cfg: &BinSah, nodes: &mut [Node], id: u32) {
    let [left, right] = nodes[id as usize]
        .children
        .map(|child| nodes[child as usize]);
    let node = &mut nodes[id as usize];
    node.count = left.count + right.count;
    node.size = 1 + left.size + right.size;
    node.height = 1 + left.height.max(right.height);
    node.cost = node.bounds.area() * cfg.traversal_cost as f64 + left.cost + right.cost;
}

/// Enter exact-sweep mode: sort the references once per axis. Descendants
/// derive their orders with stable partitions instead of sorting again.
#[allow(clippy::too_many_arguments)]
fn build_exact_region(
    ctx: &Context<'_>,
    nodes: &mut [Node],
    node_base: u32,
    refs: &mut [Reference],
    ref_base: u32,
    count: usize,
    depth: u32,
    ws: &mut Workspace,
) {
    // A region nested in another one (below a spatial split) finds the
    // store taken and starts from an empty one.
    let mut store = std::mem::take(&mut ws.region);
    store.src.clear();
    store.src.extend_from_slice(&refs[..count]);
    let src = &store.src[..];
    store.lists.clear();
    store.lists.resize(3 * count, 0);
    let (l0, rest) = store.lists.split_at_mut(count);
    let (l1, l2) = rest.split_at_mut(count);
    if count >= SCAN_PARALLEL {
        rayon::join(
            || sort_axis(src, 0, &mut Vec::new(), l0),
            || {
                rayon::join(
                    || sort_axis(src, 1, &mut Vec::new(), l1),
                    || sort_axis(src, 2, &mut Vec::new(), l2),
                )
            },
        );
    } else {
        sort_axis(src, 0, &mut store.keys, l0);
        sort_axis(src, 1, &mut store.keys, l1);
        sort_axis(src, 2, &mut store.keys, l2);
    }
    let mut proper = true;
    store.wide.clear();
    store.wide.extend(src.iter().map(|r| {
        proper &= r.bounds().min.cmple(r.bounds().max).all();
        widen(r.bounds())
    }));
    store.side.clear();
    store.side.resize_with(count, || AtomicU8::new(0));
    let region = Region {
        src,
        wide: proper.then_some(&store.wide[..]),
        side: &store.side,
    };
    exact_node(
        ctx,
        &region,
        nodes,
        node_base,
        refs,
        ref_base,
        count,
        depth,
        [l0, l1, l2],
        None,
        ws,
    );
    ws.region = store;
}

/// Move the entries of `list` whose side mark is 0 to the front, keeping the
/// relative order on both sides.
fn stable_partition(list: &mut [u32], side: &[AtomicU8], scratch: &mut Vec<u32>) {
    if scratch.len() < list.len() {
        scratch.resize(list.len(), 0);
    }
    // Every entry is written to both places; only one of the cursors moves.
    let (mut write, mut spill) = (0, 0);
    for read in 0..list.len() {
        let index = list[read];
        let right = side[index as usize].load(Relaxed) as usize;
        list[write] = index;
        scratch[spill] = index;
        write += 1 - right;
        spill += right;
    }
    list[write..].copy_from_slice(&scratch[..spill]);
}

/// One node of an exact-sweep region.
///
/// `lists[k]` holds this node's references (indices into `region.src`) in
/// centroid order along axis `k`. `array_axis` names the list that is also the
/// node's array order, i.e. the order a physically sorted builder would hold
/// its references in; `None` means the region root, whose array order is
/// `refs[..count]` itself.
#[allow(clippy::too_many_arguments)]
fn exact_node(
    ctx: &Context<'_>,
    region: &Region<'_>,
    nodes: &mut [Node],
    node_base: u32,
    refs: &mut [Reference],
    ref_base: u32,
    count: usize,
    depth: u32,
    lists: [&mut [u32]; 3],
    array_axis: Option<usize>,
    ws: &mut Workspace,
) {
    let cfg = ctx.cfg;
    let src = region.src;
    let bounds = match array_axis {
        None => scan_bounds(&src[..count]),
        Some(axis) => lists[axis]
            .iter()
            .fold(Bounds::EMPTY, |b, &i| b.union(src[i as usize].bounds())),
    };
    nodes[0] = leaf_node(cfg, bounds, ref_base, count);
    let leaf_cost = nodes[0].cost;
    // Leaves are the only place where references are written back.
    macro_rules! materialize {
        () => {
            if let Some(axis) = array_axis {
                for (dst, &i) in refs[..count].iter_mut().zip(lists[axis].iter()) {
                    *dst = src[i as usize];
                }
            }
        };
    }
    if count <= cfg.min_leaf as usize || depth == cfg.max_depth {
        materialize!();
        return;
    }
    let child_limit = cfg.leaf_capacity(cfg.max_depth - depth - 1);
    let sweep_lists = [&*lists[0], &*lists[1], &*lists[2]];
    let object = match region.wide {
        Some(wide) => exact_sweep_wide(wide, sweep_lists, &mut ws.suffix),
        None => exact_sweep(src, sweep_lists, &mut ws.suffix),
    };
    let object_cost = object.map_or(f64::INFINITY, |s| {
        s.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64
    });
    let spare = refs.len() - count;
    let mut spatial = None;
    if spare > 0 {
        if let Some(alpha) = spatial_alpha(ctx) {
            let gated = object.is_some_and(|object| {
                let [left, right] = sweep_bounds(src, lists[object.axis], object.position);
                left.intersection(right).area() <= alpha * ctx.root_area
            });
            if !gated {
                // The spatial search walks references in array order.
                let mut gather = std::mem::take(&mut ws.gather);
                gather.clear();
                match array_axis {
                    None => gather.extend_from_slice(&src[..count]),
                    Some(axis) => gather.extend(lists[axis].iter().map(|&i| src[i as usize])),
                }
                if gather.iter().any(|r| r.flags() & SPLITTABLE != 0) {
                    spatial = find_spatial_partition(
                        ctx,
                        &gather,
                        bounds,
                        object.map(|s| s.cost),
                        spare,
                        child_limit,
                        ws,
                    );
                }
                ws.gather = gather;
            }
        }
    }
    if let Some(spatial) = spatial {
        let split_cost =
            spatial.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64;
        if count <= cfg.max_leaf as usize && split_cost >= leaf_cost {
            materialize!();
            return;
        }
        // Fragments are new references: both children start fresh regions.
        let total = ws.out.len();
        refs[..total].copy_from_slice(&ws.out);
        split_and_recurse(
            ctx,
            nodes,
            node_base,
            refs,
            ref_base,
            count,
            total,
            spatial.left_count,
            depth,
            bounds,
            ws,
        );
        return;
    }
    if count <= cfg.max_leaf as usize && object_cost >= leaf_cost {
        materialize!();
        return;
    }
    let Some(split) =
        object.filter(|s| s.position <= child_limit && count - s.position <= child_limit)
    else {
        materialize!();
        let extent = scan_extent(&refs[..count]);
        let mapping = Mapping::new(
            extent.cmin.to_array(),
            extent.cmax.to_array(),
            cfg.object_bins,
        );
        let mid = median_fallback(&mut refs[..count], mapping);
        debug_assert!(mid > 0 && mid < count);
        split_and_recurse(
            ctx,
            nodes,
            node_base,
            refs,
            ref_base,
            count,
            count,
            mid,
            depth,
            bounds,
            ws,
        );
        return;
    };
    if count == 2 {
        // Both children are single references, which are leaves
        // (`min_leaf >= 1`): write them directly.
        let [left, right] = [0, 1].map(|at| src[lists[split.axis][at] as usize]);
        let left_capacity = 1 + (refs.len() - 2) / 2;
        refs[0] = left;
        refs[left_capacity] = right;
        let (root, children) = nodes.split_first_mut().unwrap();
        let left_node_capacity = 2 * left_capacity - 1;
        let left_base = node_base + 1;
        let right_base = left_base + left_node_capacity as u32;
        root.children = [left_base, right_base];
        let left_node = leaf_node(cfg, left.bounds(), ref_base, 1);
        let right_node = leaf_node(cfg, right.bounds(), ref_base + left_capacity as u32, 1);
        children[0] = left_node;
        children[left_node_capacity] = right_node;
        root.count = left_node.count + right_node.count;
        root.size = 1 + left_node.size + right_node.size;
        root.height = 1 + left_node.height.max(right_node.height);
        root.cost = bounds.area() * cfg.traversal_cost as f64 + left_node.cost + right_node.cost;
        return;
    }
    // Commit: the split axis list is already divided; the other two follow by
    // a stable partition on the side marks.
    let left_count = split.position;
    for &i in &lists[split.axis][..left_count] {
        region.side[i as usize].store(0, Relaxed);
    }
    for &i in &lists[split.axis][left_count..] {
        region.side[i as usize].store(1, Relaxed);
    }
    let [l0, l1, l2] = lists;
    if split.axis != 0 {
        stable_partition(l0, region.side, &mut ws.scratch);
    }
    if split.axis != 1 {
        stable_partition(l1, region.side, &mut ws.scratch);
    }
    if split.axis != 2 {
        stable_partition(l2, region.side, &mut ws.scratch);
    }
    let (a0, b0) = l0.split_at_mut(left_count);
    let (a1, b1) = l1.split_at_mut(left_count);
    let (a2, b2) = l2.split_at_mut(left_count);
    let right_count = count - left_count;
    let remaining = refs.len() - count;
    let left_budget = ((remaining as u64 * left_count as u64) / count as u64) as usize;
    let left_capacity = left_count + left_budget;
    let (left_refs, right_refs) = refs.split_at_mut(left_capacity);
    let (root, children) = nodes.split_first_mut().unwrap();
    let left_node_capacity = 2 * left_capacity - 1;
    let (left_nodes, right_nodes) = children.split_at_mut(left_node_capacity);
    let left_base = node_base + 1;
    let right_base = left_base + left_node_capacity as u32;
    root.children = [left_base, right_base];
    let right_ref_base = ref_base + left_capacity as u32;
    let axis = Some(split.axis);
    if count >= cfg.parallel_threshold {
        rayon::join(
            || {
                exact_node(
                    ctx,
                    region,
                    left_nodes,
                    left_base,
                    left_refs,
                    ref_base,
                    left_count,
                    depth + 1,
                    [a0, a1, a2],
                    axis,
                    ws,
                )
            },
            || {
                exact_node(
                    ctx,
                    region,
                    right_nodes,
                    right_base,
                    right_refs,
                    right_ref_base,
                    right_count,
                    depth + 1,
                    [b0, b1, b2],
                    axis,
                    &mut Workspace::default(),
                )
            },
        );
    } else {
        exact_node(
            ctx,
            region,
            left_nodes,
            left_base,
            left_refs,
            ref_base,
            left_count,
            depth + 1,
            [a0, a1, a2],
            axis,
            ws,
        );
        exact_node(
            ctx,
            region,
            right_nodes,
            right_base,
            right_refs,
            right_ref_base,
            right_count,
            depth + 1,
            [b0, b1, b2],
            axis,
            ws,
        );
    }
    root.count = left_nodes[0].count + right_nodes[0].count;
    root.size = 1 + left_nodes[0].size + right_nodes[0].size;
    root.height = 1 + left_nodes[0].height.max(right_nodes[0].height);
    root.cost =
        bounds.area() * cfg.traversal_cost as f64 + left_nodes[0].cost + right_nodes[0].cost;
}

fn compare_refs(a: &Reference, b: &Reference, axis: usize) -> Ordering {
    a.bounds()
        .center(axis)
        .total_cmp(&b.bounds().center(axis))
        .then(a.id().cmp(&b.id()))
        .then_with(|| {
            for axis in 0..3 {
                let order = a.bounds().min[axis]
                    .total_cmp(&b.bounds().min[axis])
                    .then(a.bounds().max[axis].total_cmp(&b.bounds().max[axis]));
                if order != Ordering::Equal {
                    return order;
                }
            }
            Ordering::Equal
        })
}

/// `partition` for references whose bins were recorded in `ids`: left is
/// `ids[..][axis] < position`. It performs the same swaps, on the ids as well,
/// but picks them without a branch the processor could not predict.
fn partition_recorded(
    refs: &mut [Reference],
    ids: &mut [[u8; 3]],
    axis: usize,
    position: u8,
) -> usize {
    assert_eq!(refs.len(), ids.len());
    let (mut i, mut end) = (0, refs.len());
    while i < end {
        let last = end - 1;
        let right = (ids[i][axis] >= position) as usize;
        // Left: both stay where they are. Right: they trade places.
        let pair = [refs[i], refs[last]];
        let pair_ids = [ids[i], ids[last]];
        refs[i] = pair[right];
        refs[last] = pair[1 - right];
        ids[i] = pair_ids[right];
        ids[last] = pair_ids[1 - right];
        i += 1 - right;
        end -= right;
    }
    i
}

fn partition(refs: &mut [Reference], mut left: impl FnMut(&Reference) -> bool) -> usize {
    let (mut i, mut end) = (0, refs.len());
    while i < end {
        if left(&refs[i]) {
            i += 1;
        } else {
            end -= 1;
            refs.swap(i, end);
        }
    }
    i
}

// A triangle clipped by an AABB has at most nine vertices; two further slab
// planes need at most eleven. Fixed storage avoids allocation per fragment.
#[derive(Clone, Copy)]
struct Polygon {
    points: [[f64; 3]; 12],
    len: usize,
    magnitude: f64,
}

impl Polygon {
    fn push(&mut self, point: [f64; 3]) {
        // A plane through a polygon vertex otherwise emits that vertex twice,
        // defeating the geometric vertex-count bound after repeated clipping.
        if self.len > 0 && self.points[self.len - 1] == point {
            return;
        }
        self.points[self.len] = point;
        self.len += 1;
    }

    fn reference(t: &Triangle, bounds: Bounds) -> Self {
        let mut p = Self {
            points: [[0.0; 3]; 12],
            len: 3,
            magnitude: 0.0,
        };
        for i in 0..3 {
            for axis in 0..3 {
                let x = t.vertices[i].0[axis] as f64;
                p.points[i][axis] = x;
                p.magnitude = p.magnitude.max(x.abs());
            }
        }
        // Clipping against a plane that every point already satisfies returns
        // the polygon unchanged, apart from suppressing duplicate corners the
        // first time and recording the plane's magnitude. Unsplit references
        // (the common case) therefore need no clipping at all.
        let mut raw = true;
        for axis in 0..3 {
            for (plane, keep_lower) in [
                (bounds.min[axis] as f64, false),
                (bounds.max[axis] as f64, true),
            ] {
                let outside = p.points[..p.len].iter().any(|q| {
                    if keep_lower {
                        q[axis] > plane
                    } else {
                        q[axis] < plane
                    }
                });
                if outside {
                    p = p.clip(axis, plane, keep_lower);
                } else {
                    if raw {
                        p.dedup();
                    }
                    p.magnitude = p.magnitude.max(plane.abs());
                }
                raw = false;
            }
        }
        p
    }

    /// What `clip` does to a polygon lying entirely on the kept side.
    fn dedup(&mut self) {
        let mut len = 0;
        for i in 0..self.len {
            if len > 0 && self.points[len - 1] == self.points[i] {
                continue;
            }
            self.points[len] = self.points[i];
            len += 1;
        }
        if len > 1 && self.points[0] == self.points[len - 1] {
            len -= 1;
        }
        self.len = len;
    }

    fn clip(self, axis: usize, plane: f64, keep_lower: bool) -> Self {
        let mut out = Self {
            points: [[0.0; 3]; 12],
            len: 0,
            magnitude: self.magnitude.max(plane.abs()),
        };
        if self.len == 0 {
            return out;
        }
        let inside = |p: [f64; 3]| {
            if keep_lower {
                p[axis] <= plane
            } else {
                p[axis] >= plane
            }
        };
        let mut a = self.points[self.len - 1];
        let mut a_inside = inside(a);
        for &b in &self.points[..self.len] {
            let b_inside = inside(b);
            if a_inside != b_inside {
                let t = ((plane - a[axis]) / (b[axis] - a[axis])).clamp(0.0, 1.0);
                let mut point = [0.0; 3];
                for k in 0..3 {
                    point[k] = a[k] + (b[k] - a[k]) * t;
                }
                point[axis] = plane;
                out.push(point);
            }
            if b_inside {
                out.push(b);
            }
            a = b;
            a_inside = b_inside;
        }
        if out.len > 1 && out.points[0] == out.points[out.len - 1] {
            out.len -= 1;
        }
        out
    }

    fn bounds(self, reference: Bounds) -> Bounds {
        if self.len == 0 {
            return Bounds::EMPTY;
        }
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for p in &self.points[..self.len] {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }
        // Cover double arithmetic cancellation as well as f64 -> f32 rounding.
        // Intersect with the prior conservative reference to avoid box growth.
        let pad = 64.0 * f64::EPSILON * self.magnitude;
        let mut bounds = Bounds::EMPTY;
        for axis in 0..3 {
            bounds.min[axis] = round_down(min[axis] - pad).max(reference.min[axis]);
            bounds.max[axis] = round_up(max[axis] + pad).min(reference.max[axis]);
        }
        bounds
    }
}

fn next_down(value: f32) -> f32 {
    if value == f32::NEG_INFINITY {
        return value;
    }
    if value == 0.0 {
        return -f32::from_bits(1);
    }
    f32::from_bits(if value > 0.0 {
        value.to_bits() - 1
    } else {
        value.to_bits() + 1
    })
}

fn next_up(value: f32) -> f32 {
    if value == f32::INFINITY {
        return value;
    }
    if value == 0.0 {
        return f32::from_bits(1);
    }
    f32::from_bits(if value > 0.0 {
        value.to_bits() + 1
    } else {
        value.to_bits() - 1
    })
}

fn round_down(value: f64) -> f32 {
    let rounded = value as f32;
    if rounded as f64 > value {
        next_down(rounded)
    } else {
        rounded
    }
}

fn round_up(value: f64) -> f32 {
    let rounded = value as f32;
    if (rounded as f64) < value {
        next_up(rounded)
    } else {
        rounded
    }
}

#[inline]
fn intersect(a: [f64; 3], b: [f64; 3], axis: usize, plane: f64) -> [f64; 3] {
    let t = ((plane - a[axis]) / (b[axis] - a[axis])).clamp(0.0, 1.0);
    let mut point = [0.0; 3];
    for k in 0..3 {
        point[k] = a[k] + (b[k] - a[k]) * t;
    }
    point[axis] = plane;
    point
}

/// Running coordinate extremes of a point set.
#[derive(Clone, Copy)]
struct PointExtent {
    min: [f64; 3],
    max: [f64; 3],
    any: bool,
}

impl PointExtent {
    const EMPTY: Self = Self {
        min: [f64::INFINITY; 3],
        max: [f64::NEG_INFINITY; 3],
        any: false,
    };

    #[inline]
    fn add(&mut self, p: &[f64; 3]) {
        for axis in 0..3 {
            self.min[axis] = self.min[axis].min(p[axis]);
            self.max[axis] = self.max[axis].max(p[axis]);
        }
        self.any = true;
    }

    /// The conservative single-precision box `Polygon::bounds` would report
    /// for these points.
    #[inline]
    fn bounds(&self, magnitude: f64, reference: Bounds) -> Bounds {
        if !self.any {
            return Bounds::EMPTY;
        }
        conservative_bounds(&self.min, &self.max, magnitude, reference)
    }
}

// Cover double arithmetic cancellation as well as f64 -> f32 rounding.
// Intersect with the prior conservative reference to avoid box growth.
#[inline]
fn conservative_bounds(
    min: &[f64; 3],
    max: &[f64; 3],
    magnitude: f64,
    reference: Bounds,
) -> Bounds {
    let pad = 64.0 * f64::EPSILON * magnitude;
    let mut bounds = Bounds::EMPTY;
    for axis in 0..3 {
        bounds.min[axis] = round_down(min[axis] - pad).max(reference.min[axis]);
        bounds.max[axis] = round_up(max[axis] + pad).min(reference.max[axis]);
    }
    bounds
}

impl Polygon {
    /// Coordinate extremes of the polygon's own points.
    #[inline]
    fn extent(&self) -> PointExtent {
        let mut extent = PointExtent::EMPTY;
        for p in &self.points[..self.len] {
            extent.add(p);
        }
        extent
    }

    /// Extremes of the points `self.clip(axis, lower, false).clip(axis, upper,
    /// true)` would contain, without building either polygon.
    ///
    /// Each directed edge is classified against the lower plane exactly as the
    /// first clip does; the part that survives is then classified against the
    /// upper plane exactly as the second clip does, including which endpoints
    /// the second intersection is interpolated from. Duplicate suppression in
    /// `push` never changes the point set, so it is not replayed.
    #[inline]
    fn slab_extent(&self, axis: usize, lower: f64, upper: f64) -> PointExtent {
        let mut extent = PointExtent::EMPTY;
        if self.len == 0 {
            return extent;
        }
        // Whether a point lying on the lower plane passes the upper clip.
        let lower_passes = lower <= upper;
        let mut a = self.points[self.len - 1];
        for &c in &self.points[..self.len] {
            let a_above = a[axis] >= lower;
            let c_above = c[axis] >= lower;
            if a_above && c_above {
                let a_below = a[axis] <= upper;
                let c_below = c[axis] <= upper;
                if a_below != c_below {
                    extent.add(&intersect(a, c, axis, upper));
                }
                if c_below {
                    extent.add(&c);
                }
            } else if c_above {
                // Entering: the first clip emits x then c.
                let x = intersect(a, c, axis, lower);
                let c_below = c[axis] <= upper;
                if lower_passes {
                    extent.add(&x);
                }
                if lower_passes != c_below {
                    extent.add(&intersect(x, c, axis, upper));
                }
                if c_below {
                    extent.add(&c);
                }
            } else if a_above {
                // Leaving: the first clip emits x after a.
                let x = intersect(a, c, axis, lower);
                let a_below = a[axis] <= upper;
                if a_below != lower_passes {
                    extent.add(&intersect(a, x, axis, upper));
                }
                if lower_passes {
                    extent.add(&x);
                }
            }
            a = c;
        }
        extent
    }

    /// `[self.clip(axis, plane, true).bounds(reference),
    ///   self.clip(axis, plane, false).bounds(reference)]` in one pass.
    #[inline]
    fn split_bounds(&self, axis: usize, plane: f64, reference: Bounds) -> [Bounds; 2] {
        let mut lower = PointExtent::EMPTY;
        let mut upper = PointExtent::EMPTY;
        if self.len > 0 {
            let mut a = self.points[self.len - 1];
            for &c in &self.points[..self.len] {
                let a_low = a[axis] <= plane;
                let c_low = c[axis] <= plane;
                let a_high = a[axis] >= plane;
                let c_high = c[axis] >= plane;
                if a_low != c_low || a_high != c_high {
                    let x = intersect(a, c, axis, plane);
                    if a_low != c_low {
                        lower.add(&x);
                    }
                    if a_high != c_high {
                        upper.add(&x);
                    }
                }
                if c_low {
                    lower.add(&c);
                }
                if c_high {
                    upper.add(&c);
                }
                a = c;
            }
        }
        let magnitude = self.magnitude.max(plane.abs());
        [
            lower.bounds(magnitude, reference),
            upper.bounds(magnitude, reference),
        ]
    }
}

#[derive(Clone, Copy)]
struct SpatialBin {
    bounds: Bounds,
    enter: u32,
    exit: u32,
}

impl SpatialBin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        enter: 0,
        exit: 0,
    };
}

/// Per-axis spatial bins. Bins are cleared lazily through `touched`, so a
/// small node pays for the bins it uses rather than for all of them.
#[derive(Default)]
struct SpatialBins {
    bins: Vec<SpatialBin>,
    touched: [[u64; MAX_SPATIAL_BINS / 64]; 3],
    bin_count: usize,
}

impl SpatialBins {
    fn reset(&mut self, bin_count: usize) {
        if self.bins.len() < 3 * bin_count {
            self.bins.resize(3 * bin_count, SpatialBin::EMPTY);
        }
        self.touched = [[0; MAX_SPATIAL_BINS / 64]; 3];
        self.bin_count = bin_count;
    }

    #[inline]
    fn is_touched(&self, axis: usize, bin: usize) -> bool {
        self.touched[axis][bin >> 6] & (1u64 << (bin & 63)) != 0
    }

    #[inline]
    fn bin(&mut self, axis: usize, bin: usize) -> &mut SpatialBin {
        let slot = &mut self.bins[axis * self.bin_count + bin];
        let word = &mut self.touched[axis][bin >> 6];
        let bit = 1u64 << (bin & 63);
        if *word & bit == 0 {
            *word |= bit;
            *slot = SpatialBin::EMPTY;
        }
        slot
    }

    fn merge(&mut self, other: &SpatialBins) {
        for axis in 0..3 {
            for bin in 0..other.bin_count {
                if other.is_touched(axis, bin) {
                    let from = other.bins[axis * other.bin_count + bin];
                    let into = self.bin(axis, bin);
                    into.bounds = into.bounds.union(from.bounds);
                    into.enter += from.enter;
                    into.exit += from.exit;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SpatialAxis {
    active: bool,
    min: f64,
    extent: f64,
    bin_count: usize,
}

impl SpatialAxis {
    #[inline]
    fn index(&self, x: f64) -> usize {
        (((x - self.min) / self.extent * self.bin_count as f64).max(0.0) as usize)
            .min(self.bin_count - 1)
    }
}

/// Add one reference to the spatial bins of every active axis.
#[inline]
fn bin_reference(
    ctx: &Context<'_>,
    r: &Reference,
    axes: &[SpatialAxis; 3],
    planes: &[f64],
    bins: &mut SpatialBins,
) {
    let bin_count = bins.bin_count;
    if r.flags() & SPLITTABLE == 0 {
        for (axis, spatial) in axes.iter().enumerate() {
            if spatial.active {
                let bin = bins.bin(axis, spatial.index(r.bounds().center(axis)));
                bin.bounds = bin.bounds.union(r.bounds());
                bin.enter += 1;
                bin.exit += 1;
            }
        }
        return;
    }
    let polygon = Polygon::reference(&ctx.triangles[r.id() as usize], r.bounds());
    let whole = polygon.extent();
    for (axis, spatial) in axes.iter().enumerate() {
        if !spatial.active {
            continue;
        }
        let planes = &planes[axis * (bin_count + 1)..][..bin_count + 1];
        let first_bin = spatial.index(r.bounds().min[axis] as f64);
        let last_bin = spatial.index(r.bounds().max[axis] as f64);
        let mut first = usize::MAX;
        let mut last = 0;
        for b in first_bin..=last_bin {
            let (lower, upper) = (planes[b], planes[b + 1]);
            // Entirely inside the slab: neither clip changes the point set.
            let extent = if whole.any && whole.min[axis] >= lower && whole.max[axis] <= upper {
                whole
            } else {
                polygon.slab_extent(axis, lower, upper)
            };
            let magnitude = polygon.magnitude.max(lower.abs()).max(upper.abs());
            let fragment = extent.bounds(magnitude, r.bounds());
            if fragment.empty() {
                continue;
            }
            let bin = bins.bin(axis, b);
            bin.bounds = bin.bounds.union(fragment);
            if first == usize::MAX {
                first = b;
            }
            last = b;
        }
        if first != usize::MAX {
            bins.bin(axis, first).enter += 1;
            bins.bin(axis, last).exit += 1;
        } else {
            // Numerical degeneracy: retain the entire reference.
            let bin = bins.bin(axis, spatial.index(r.bounds().center(axis)));
            bin.bounds = bin.bounds.union(r.bounds());
            bin.enter += 1;
            bin.exit += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct SpatialPartition {
    left_count: usize,
    cost: f64,
}

/// Search for a spatial split of `refs` (given in the node's array order).
/// On success the partitioned references are left in `ws.out`.
#[inline(never)]
fn find_spatial_partition(
    ctx: &Context<'_>,
    refs: &[Reference],
    bounds: Bounds,
    object_cost: Option<f64>,
    budget: usize,
    child_limit: usize,
    ws: &mut Workspace,
) -> Option<SpatialPartition> {
    let bin_count = ctx.cfg.spatial_bins;
    let mut axes = [SpatialAxis {
        active: false,
        min: 0.0,
        extent: 0.0,
        bin_count,
    }; 3];
    ws.planes.clear();
    ws.planes.resize(3 * (bin_count + 1), 0.0);
    for axis in 0..3 {
        let min = bounds.min[axis] as f64;
        let extent = bounds.max[axis] as f64 - min;
        if extent <= 0.0 {
            continue;
        }
        axes[axis] = SpatialAxis {
            active: true,
            min,
            extent,
            bin_count,
        };
        // f32 representable planes are shared by evaluation and commit.
        for i in 0..=bin_count {
            let t = i as f64 / bin_count as f64;
            ws.planes[axis * (bin_count + 1) + i] =
                ((1.0 - t) * min + t * bounds.max[axis] as f64) as f32 as f64;
        }
    }
    if refs.len() >= SCAN_PARALLEL {
        // Bin boxes only feed areas and counts are sums: any grouping is exact.
        let planes = &ws.planes;
        let merged = refs
            .par_chunks(SCAN_CHUNK)
            .map(|chunk| {
                let mut bins = SpatialBins::default();
                bins.reset(bin_count);
                for r in chunk {
                    bin_reference(ctx, r, &axes, planes, &mut bins);
                }
                Some(bins)
            })
            .reduce(
                || None,
                |a, b| match (a, b) {
                    (Some(mut a), Some(b)) => {
                        a.merge(&b);
                        Some(a)
                    }
                    (a, b) => a.or(b),
                },
            );
        ws.bins = merged.unwrap_or_default();
        if ws.bins.bin_count != bin_count {
            ws.bins.reset(bin_count);
        }
    } else {
        ws.bins.reset(bin_count);
        for r in refs {
            bin_reference(ctx, r, &axes, &ws.planes, &mut ws.bins);
        }
    }
    let mut best: Option<(f64, usize, f64)> = None;
    let mut suffix_area = [0.0f64; MAX_SPATIAL_BINS];
    let mut suffix_count = [0usize; MAX_SPATIAL_BINS];
    for (axis, spatial) in axes.iter().enumerate() {
        if !spatial.active {
            continue;
        }
        let bins = &ws.bins;
        let planes = &ws.planes[axis * (bin_count + 1)..][..bin_count + 1];
        // An untouched bin changes neither box nor count, so the area of the
        // running union is recomputed only when a touched bin is absorbed.
        let mut right = Bounds::EMPTY;
        let mut right_area = 0.0;
        let mut right_count = 0usize;
        for i in (1..bin_count).rev() {
            if bins.is_touched(axis, i) {
                let bin = &bins.bins[axis * bin_count + i];
                right = right.union(bin.bounds);
                right_count += bin.exit as usize;
                right_area = right.area();
            }
            suffix_area[i] = right_area;
            suffix_count[i] = right_count;
        }
        let mut left = Bounds::EMPTY;
        let mut left_area = 0.0;
        let mut left_count = 0usize;
        let (min, extent) = (spatial.min, spatial.extent);
        for i in 1..bin_count {
            if bins.is_touched(axis, i - 1) {
                let bin = &bins.bins[axis * bin_count + i - 1];
                left = left.union(bin.bounds);
                left_count += bin.enter as usize;
                left_area = left.area();
            }
            let position = planes[i];
            if left_count == 0
                || suffix_count[i] == 0
                || position <= min
                || position >= min + extent
            {
                continue;
            }
            let cost = left_area * left_count as f64 + suffix_area[i] * suffix_count[i] as f64;
            if best.is_none_or(|best| cost < best.0) {
                best = Some((cost, axis, position));
            }
        }
    }
    let (_, axis, plane) = best?;
    let spatial = spatial_partition(ctx, refs, axis, plane, budget, ws)?;
    if spatial.left_count > child_limit || ws.out.len() - spatial.left_count > child_limit {
        return None;
    }
    // Binning is an estimate. Unsplitting/rounding can alter costs and counts;
    // only accept the actual partition when it improves the actual alternative.
    if object_cost.is_some_and(|object_cost| spatial.cost >= object_cost) {
        return None;
    }
    Some(spatial)
}

/// The left/right fragment boxes of one reference for a split at `plane`.
#[inline]
fn split_reference(ctx: &Context<'_>, r: &Reference, axis: usize, plane: f64) -> [Bounds; 2] {
    let mut pair = [Bounds::EMPTY; 2];
    if r.bounds().max[axis] as f64 <= plane {
        pair[0] = r.bounds();
    } else if r.bounds().min[axis] as f64 >= plane {
        pair[1] = r.bounds();
    } else if r.flags() & SPLITTABLE != 0 {
        let polygon = Polygon::reference(&ctx.triangles[r.id() as usize], r.bounds());
        pair = polygon.split_bounds(axis, plane, r.bounds());
        if pair[0].empty() && pair[1].empty() {
            pair[usize::from(r.bounds().center(axis) >= plane)] = r.bounds();
        }
    } else {
        pair[usize::from(r.bounds().center(axis) >= plane)] = r.bounds();
    }
    pair
}

fn spatial_partition(
    ctx: &Context<'_>,
    refs: &[Reference],
    axis: usize,
    plane: f64,
    budget: usize,
    ws: &mut Workspace,
) -> Option<SpatialPartition> {
    let fragments = &mut ws.fragments;
    if refs.len() >= SCAN_PARALLEL {
        refs.par_iter()
            .map(|r| split_reference(ctx, r, axis, plane))
            .collect_into_vec(fragments);
    } else {
        fragments.clear();
        fragments.extend(refs.iter().map(|r| split_reference(ctx, r, axis, plane)));
    }
    let mut bounds = [Bounds::EMPTY; 2];
    let mut counts = [0usize; 2];
    let mut duplicates = 0;
    for pair in fragments.iter() {
        for side in 0..2 {
            if !pair[side].empty() {
                bounds[side] = bounds[side].union(pair[side]);
                counts[side] += 1;
            }
        }
        if !pair[0].empty() && !pair[1].empty() {
            duplicates += 1;
        }
    }
    // Deterministic, greedy SBVH unsplitting. Aggregate boxes may retain stale
    // extrema while removing fragments; this overestimates cost, never coverage.
    // The aggregate areas only change when a fragment is merged back.
    let mut areas = [bounds[0].area(), bounds[1].area()];
    for (r, pair) in refs.iter().zip(fragments.iter_mut()) {
        if pair[0].empty() || pair[1].empty() {
            continue;
        }
        let duplicate_cost = areas[0] * counts[0] as f64 + areas[1] * counts[1] as f64;
        let left_box = bounds[0].union(r.bounds());
        let right_box = bounds[1].union(r.bounds());
        let left_cost = if counts[1] > 1 {
            left_box.area() * counts[0] as f64 + areas[1] * (counts[1] - 1) as f64
        } else {
            f64::INFINITY
        };
        let right_cost = if counts[0] > 1 {
            areas[0] * (counts[0] - 1) as f64 + right_box.area() * counts[1] as f64
        } else {
            f64::INFINITY
        };
        let force = duplicates > budget;
        if left_cost <= right_cost && (left_cost < duplicate_cost || force) && left_cost.is_finite()
        {
            *pair = [r.bounds(), Bounds::EMPTY];
            bounds[0] = left_box;
            areas[0] = left_box.area();
            counts[1] -= 1;
            duplicates -= 1;
        } else if (right_cost < duplicate_cost || force) && right_cost.is_finite() {
            *pair = [Bounds::EMPTY, r.bounds()];
            bounds[1] = right_box;
            areas[1] = right_box.area();
            counts[0] -= 1;
            duplicates -= 1;
        }
    }
    if duplicates > budget || counts.contains(&0) {
        return None;
    }
    let out = &mut ws.out;
    out.clear();
    out.reserve(refs.len() + duplicates);
    let mut actual = [Bounds::EMPTY; 2];
    for (r, pair) in refs.iter().zip(fragments.iter()) {
        for side in 0..2 {
            if pair[side].empty() {
                continue;
            }
            actual[side] = actual[side].union(pair[side]);
            out.push(Reference::new(
                pair[side],
                r.id(),
                (r.flags() & SPLITTABLE) | if side == 0 { LEFT } else { 0 },
            ));
        }
    }
    let left_count = partition(out, |r| r.flags() & LEFT != 0);
    let cost =
        actual[0].area() * left_count as f64 + actual[1].area() * (out.len() - left_count) as f64;
    Some(SpatialPartition { left_count, cost })
}

fn normalized_cost(cost: f64, area: f64) -> f64 {
    if area > 0.0 { cost / area } else { 0.0 }
}

#[inline]
fn refit_from(cfg: &BinSah, node: &mut Node, left: &Node, right: &Node) {
    node.bounds = left.bounds.union(right.bounds);
    node.count = left.count + right.count;
    node.size = 1 + left.size + right.size;
    node.height = 1 + left.height.max(right.height);
    node.cost = node.bounds.area() * cfg.traversal_cost as f64 + left.cost + right.cost;
}

fn refit(cfg: &BinSah, nodes: &mut [Node], id: usize) {
    if nodes[id].leaf() {
        return;
    }
    let [left, right] = nodes[id].children.map(|i| nodes[i as usize]);
    refit_from(cfg, &mut nodes[id], &left, &right);
}

/// Shared view of the node arena for subtree-parallel optimization.
///
/// Two tasks never touch the same node: a task owns exactly the nodes
/// reachable from its subtree root, a treelet rewrite only permutes nodes
/// inside the subtree it is rooted at, and a parent runs only after both of
/// its child tasks have joined. After the first pass a subtree's nodes are no
/// longer contiguous in the arena, so this ownership cannot be expressed with
/// `split_at_mut`.
#[derive(Clone, Copy)]
struct NodeCells<'a> {
    nodes: *mut Node,
    len: usize,
    _arena: PhantomData<&'a mut [Node]>,
}

// SAFETY: see the ownership rule above; `Node` is plain data.
unsafe impl Send for NodeCells<'_> {}
unsafe impl Sync for NodeCells<'_> {}

impl<'a> NodeCells<'a> {
    fn new(nodes: &'a mut [Node]) -> Self {
        Self {
            nodes: nodes.as_mut_ptr(),
            len: nodes.len(),
            _arena: PhantomData,
        }
    }

    /// SAFETY: `id` must belong to the subtree owned by the calling task.
    #[inline]
    unsafe fn get(&self, id: u32) -> Node {
        debug_assert!((id as usize) < self.len);
        *self.nodes.add(id as usize)
    }

    /// SAFETY: as `get`; the returned borrow must not outlive the task's
    /// ownership and must not overlap another borrow of the same node.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(&self, id: u32) -> &mut Node {
        debug_assert!((id as usize) < self.len);
        &mut *self.nodes.add(id as usize)
    }
}

/// One bottom-up treelet pass over the whole tree; returns the number of
/// changes. `reuse` lets the pass skip subtrees that the previous pass left
/// settled; it must be false if anything else has modified the tree since.
fn optimize_pass(cfg: &BinSah, nodes: &mut [Node], reuse: bool) -> u32 {
    let cells = NodeCells::new(nodes);
    // SAFETY: the root task owns the whole arena for the borrow's duration.
    unsafe { optimize_subtree(cfg, cells, 0, 0, reuse) }
}

/// Bottom-up treelet optimization of the subtree under `id`. Children are
/// independent, so any post-order gives the same tree as a sequential pass.
///
/// SAFETY: the caller owns every node reachable from `id`.
unsafe fn optimize_subtree(
    cfg: &BinSah,
    cells: NodeCells<'_>,
    id: u32,
    depth: u32,
    reuse: bool,
) -> u32 {
    let node = cells.get(id);
    if node.leaf() {
        return 0;
    }
    // The depth limit only enters through the treelet search, which rejects
    // arrangements that would end deeper than `max_depth`. No arrangement at
    // a node of this subtree reaches more than `MAX_TREELET - 2` levels below
    // the subtree's own height, so with that much room the limit rejects
    // nothing in it.
    let roomy =
        |height: u16| depth + height as u32 + (MAX_TREELET as u32 - 2) <= cfg.max_depth;
    // A settled subtree has not changed since a pass decided to leave all of
    // it alone. With room to spare then and now, this pass would take the
    // same decisions on the same inputs.
    if reuse && node.settled && roomy(node.height) {
        return 0;
    }
    let [left, right] = node.children;
    let mut changes = if node.count >= TREELET_PARALLEL {
        let (a, b) = rayon::join(
            || unsafe { optimize_subtree(cfg, cells, left, depth + 1, reuse) },
            || unsafe { optimize_subtree(cfg, cells, right, depth + 1, reuse) },
        );
        a.wrapping_add(b)
    } else {
        optimize_subtree(cfg, cells, left, depth + 1, reuse)
            .wrapping_add(optimize_subtree(cfg, cells, right, depth + 1, reuse))
    };
    let (left, right) = (cells.get(left), cells.get(right));
    refit_from(cfg, cells.get_mut(id), &left, &right);
    if optimize_treelet(cfg, cells, id, depth) {
        changes = changes.wrapping_add(1);
    }
    let node = cells.get_mut(id);
    let leaf_cost = node.bounds.area() * node.count as f64 * cfg.intersect_cost as f64;
    if node.count <= cfg.max_leaf && leaf_cost < node.cost {
        node.collapsed = true;
        node.size = 1;
        node.height = 0;
        node.cost = leaf_cost;
        changes = changes.wrapping_add(1);
    }
    node.settled = changes == 0 && roomy(node.height);
    changes
}

const TREELET_STATES: usize = 1 << MAX_TREELET;
/// Sum over all non-singleton masks of the proper subsets holding the low bit.
const TREELET_SPLITS: usize = 966;

/// For every treelet mask, its candidate left subsets in the search order of
/// the subset recurrence `s = (s - 1) & mask`, restricted to subsets that
/// contain the mask's lowest bit. A table removes that recurrence's serial
/// dependency from the inner loop.
struct SplitTable {
    subsets: [u8; TREELET_SPLITS],
    start: [u16; TREELET_STATES + 1],
}

const fn split_table() -> SplitTable {
    let mut subsets = [0u8; TREELET_SPLITS];
    let mut start = [0u16; TREELET_STATES + 1];
    let mut n = 0usize;
    let mut mask = 1usize;
    while mask < TREELET_STATES {
        start[mask] = n as u16;
        if mask & (mask - 1) != 0 {
            let bit = mask & mask.wrapping_neg();
            let mut subset = (mask - 1) & mask;
            while subset != 0 {
                if subset & bit != 0 {
                    subsets[n] = subset as u8;
                    n += 1;
                }
                subset = (subset - 1) & mask;
            }
        }
        mask += 1;
    }
    assert!(n == TREELET_SPLITS);
    start[TREELET_STATES] = n as u16;
    SplitTable { subsets, start }
}

static SPLITS: SplitTable = split_table();

/// Search key of "no candidate yet": infinite cost, height 0 and a position
/// past every candidate list. Any real candidate with a finite cost is lower;
/// one with an infinite cost has a height of at least 1 and is not.
const TREELET_NO_SPLIT: u128 = ((f64::INFINITY.to_bits() as u128) << 64) | u32::MAX as u128;

/// SAFETY: the caller owns every node reachable from `root`.
#[inline(never)]
unsafe fn optimize_treelet(cfg: &BinSah, cells: NodeCells<'_>, root: u32, depth: u32) -> bool {
    let root_node = cells.get(root);
    let mut frontier = [0u32; MAX_TREELET];
    let mut leaves = [Node::EMPTY; MAX_TREELET];
    let mut areas = [0.0f64; MAX_TREELET];
    let mut slots = [0u32; MAX_TREELET - 1];
    let mut len = 2;
    let mut slot_len = 1;
    slots[0] = root;
    for i in 0..2 {
        frontier[i] = root_node.children[i];
        leaves[i] = cells.get(frontier[i]);
        areas[i] = leaves[i].bounds.area();
    }
    while len < cfg.treelet_size {
        // Largest expandable frontier box; the lowest index wins ties.
        let mut expand = usize::MAX;
        let mut expand_area = f64::NEG_INFINITY;
        for i in 0..len {
            if !leaves[i].leaf() && areas[i] > expand_area {
                expand = i;
                expand_area = areas[i];
            }
        }
        if expand == usize::MAX {
            break;
        }
        slots[slot_len] = frontier[expand];
        slot_len += 1;
        let children = leaves[expand].children;
        for (at, child) in [(expand, children[0]), (len, children[1])] {
            frontier[at] = child;
            leaves[at] = cells.get(child);
            areas[at] = leaves[at].bounds.area();
        }
        len += 1;
    }
    if len < 3 {
        return false;
    }
    let mut boxes = [Bounds::EMPTY; TREELET_STATES];
    let mut costs = [f64::INFINITY; TREELET_STATES];
    let mut heights = [0u16; TREELET_STATES];
    let mut split = [0u8; TREELET_STATES];
    let end = 1usize << len;
    let traversal_cost = cfg.traversal_cost as f64;
    // No arrangement of the treelet is more than `len - 1` levels taller than
    // its tallest leaf, so the depth limit can only exclude a candidate when
    // that worst case would exceed it.
    let tallest = leaves[..len].iter().map(|leaf| leaf.height).max().unwrap_or(0);
    let unconstrained = depth + tallest as u32 + len as u32 - 1 <= cfg.max_depth;
    for mask in 1..end {
        let index = mask.trailing_zeros() as usize;
        let bit = 1usize << index;
        if mask == bit {
            boxes[mask] = leaves[index].bounds;
            costs[mask] = leaves[index].cost;
            heights[mask] = leaves[index].height;
            continue;
        }
        let bounds = boxes[mask ^ bit].union(boxes[bit]);
        boxes[mask] = bounds;
        let traversal = bounds.area() * traversal_cost;
        let candidates =
            &SPLITS.subsets[SPLITS.start[mask] as usize..SPLITS.start[mask + 1] as usize];
        // The winner is the lowest cost, then the lowest height, then the
        // first candidate. Costs are never negative, so their bit patterns
        // order like the numbers and the search can run on integers without
        // branches.
        let cost_bits = |subset: u8| {
            let subset = subset as usize & (TREELET_STATES - 1);
            let other = (mask ^ subset) & (TREELET_STATES - 1);
            (traversal + costs[subset] + costs[other]).to_bits()
        };
        // Common case: find the first lowest cost, two candidates at a time,
        // and notice whether any candidate ever tied the best so far. Every
        // tie for the final lowest cost is among those.
        let mut best = [u64::MAX; 2];
        let mut at = [0usize; 2];
        let mut tie = false;
        let mut pairs = candidates.chunks_exact(2);
        let mut position = 0;
        for pair in &mut pairs {
            for lane in 0..2 {
                let bits = cost_bits(pair[lane]);
                tie |= bits == best[lane];
                let lower = bits < best[lane];
                best[lane] = if lower { bits } else { best[lane] };
                at[lane] = if lower { position + lane } else { at[lane] };
            }
            position += 2;
        }
        for &subset in pairs.remainder() {
            let bits = cost_bits(subset);
            tie |= bits == best[0];
            let lower = bits < best[0];
            best[0] = if lower { bits } else { best[0] };
            at[0] = if lower { position } else { at[0] };
        }
        tie |= best[0] == best[1];
        if unconstrained && !tie {
            let lane = (best[1] < best[0]) as usize;
            let subset = candidates[at[lane]];
            let other = mask ^ subset as usize;
            costs[mask] = f64::from_bits(best[lane]);
            heights[mask] = 1 + heights[subset as usize].max(heights[other]);
            split[mask] = subset;
            continue;
        }
        // Ties and the depth limit need the heights as well: one integer
        // minimum over (cost, height, position).
        let mut best = TREELET_NO_SPLIT;
        for (position, &subset) in candidates.iter().enumerate() {
            let subset = subset as usize & (TREELET_STATES - 1);
            let other = (mask ^ subset) & (TREELET_STATES - 1);
            let cost = traversal + costs[subset] + costs[other];
            let height = 1 + heights[subset].max(heights[other]);
            let key = ((cost.to_bits() as u128) << 64)
                | ((height as u128) << 32)
                | position as u128;
            // A candidate that would exceed the depth limit never wins.
            let excluded = (depth + height as u32 > cfg.max_depth) as u128;
            best = best.min(key | excluded.wrapping_neg());
        }
        costs[mask] = f64::from_bits((best >> 64) as u64);
        heights[mask] = (best >> 32) as u16;
        split[mask] = candidates.get(best as u32 as usize).copied().unwrap_or(0);
    }
    let full = end - 1;
    if costs[full] >= root_node.cost * (1.0 - 1e-12) || !costs[full].is_finite() {
        return false;
    }
    let mut cursor = 0;
    rebuild_treelet(
        cfg,
        cells,
        &frontier,
        &slots[..slot_len],
        &split,
        full,
        &mut cursor,
    );
    debug_assert_eq!(cursor, slot_len);
    true
}

/// SAFETY: the caller owns every node named by `frontier` and `slots`.
unsafe fn rebuild_treelet(
    cfg: &BinSah,
    cells: NodeCells<'_>,
    frontier: &[u32; MAX_TREELET],
    slots: &[u32],
    split: &[u8; TREELET_STATES],
    mask: usize,
    cursor: &mut usize,
) -> u32 {
    if mask.is_power_of_two() {
        return frontier[mask.trailing_zeros() as usize];
    }
    let id = slots[*cursor];
    *cursor += 1;
    let left_mask = split[mask] as usize;
    let left = rebuild_treelet(cfg, cells, frontier, slots, split, left_mask, cursor);
    let right = rebuild_treelet(
        cfg,
        cells,
        frontier,
        slots,
        split,
        mask ^ left_mask,
        cursor,
    );
    let (left_node, right_node) = (cells.get(left), cells.get(right));
    let node = cells.get_mut(id);
    node.children = [left, right];
    node.collapsed = false;
    node.settled = false;
    refit_from(cfg, node, &left_node, &right_node);
    id
}

/// Write the primitive ids under a leaf (or collapsed subtree) to `out[*len..]`.
fn write_leaf_ids(nodes: &[Node], refs: &[Reference], id: u32, out: &mut [u32], len: &mut usize) {
    let node = nodes[id as usize];
    if node.children[0] == NONE {
        let first = node.first as usize;
        for r in &refs[first..first + node.count as usize] {
            out[*len] = r.id();
            *len += 1;
        }
    } else {
        // A collapsed node retains its source subtree solely to gather records.
        write_leaf_ids(nodes, refs, node.children[0], out, len);
        write_leaf_ids(nodes, refs, node.children[1], out, len);
    }
}

#[derive(Clone, Copy, Default)]
struct FlatStats {
    max_depth: u32,
    leaf_count: u32,
    max_leaf_size: u32,
}

impl FlatStats {
    fn merge(self, other: Self) -> Self {
        Self {
            max_depth: self.max_depth.max(other.max_depth),
            leaf_count: self.leaf_count + other.leaf_count,
            max_leaf_size: self.max_leaf_size.max(other.max_leaf_size),
        }
    }
}

/// A run of output primitive slots that ended up shorter than reserved
/// because duplicate fragments of one primitive met in a leaf.
#[derive(Clone, Copy)]
struct FlatGap {
    /// One past the last id actually written by the task.
    end: u32,
    removed: u32,
}

struct Flattener<'a> {
    cfg: &'a BinSah,
    arena: &'a [Node],
    refs: &'a [Reference],
    gaps: std::sync::Mutex<Vec<FlatGap>>,
}

/// Output owned by one subtree. In sibling-pair depth-first order a subtree's
/// descendants, primitives and visit-order terms are each contiguous, and the
/// arena's subtree sizes say exactly where they go.
struct FlatSlot<'o> {
    /// The subtree root's own node.
    node: &'o mut BvhNode,
    /// The root's descendants; global index of `pairs[0]` is `pair_base`.
    pairs: &'o mut [BvhNode],
    pair_base: u32,
    /// Reserved primitive slots (`count` of them); global index `id_base`.
    ids: &'o mut [u32],
    id_base: u32,
    /// One SAH term per node, in visit order.
    terms: &'o mut [f64],
}

impl Flattener<'_> {
    /// Flatten the subtree under `id`, splitting into Rayon tasks while it is
    /// large. Returns its statistics.
    fn emit(&self, id: u32, depth: u32, slot: FlatSlot<'_>) -> FlatStats {
        let node = self.arena[id as usize];
        if node.leaf() || node.size <= FLATTEN_PARALLEL {
            let reserved = slot.ids.len() as u32;
            let id_base = slot.id_base;
            let mut written = 0usize;
            let stats = self.emit_sequential(id, depth, slot, &mut written);
            if written as u32 != reserved {
                self.gaps.lock().unwrap().push(FlatGap {
                    end: id_base + written as u32,
                    removed: reserved - written as u32,
                });
            }
            return stats;
        }
        let left = self.arena[node.children[0] as usize];
        let (pair, rest) = slot.pairs.split_at_mut(2);
        let (left_node, right_node) = pair.split_at_mut(1);
        let (left_pairs, right_pairs) = rest.split_at_mut(left.size as usize - 1);
        let (left_ids, right_ids) = slot.ids.split_at_mut(left.count as usize);
        let (term, rest) = slot.terms.split_first_mut().unwrap();
        let (left_terms, right_terms) = rest.split_at_mut(left.size as usize);
        *slot.node = BvhNode::interior(
            node.bounds.min.into(),
            node.bounds.max.into(),
            slot.pair_base,
        );
        *term = node.bounds.area() * self.cfg.traversal_cost as f64;
        let left_slot = FlatSlot {
            node: &mut left_node[0],
            pairs: left_pairs,
            pair_base: slot.pair_base + 2,
            ids: left_ids,
            id_base: slot.id_base,
            terms: left_terms,
        };
        let right_slot = FlatSlot {
            node: &mut right_node[0],
            pairs: right_pairs,
            pair_base: slot.pair_base + 1 + left.size,
            ids: right_ids,
            id_base: slot.id_base + left.count,
            terms: right_terms,
        };
        let (a, b) = rayon::join(
            || self.emit(node.children[0], depth + 1, left_slot),
            || self.emit(node.children[1], depth + 1, right_slot),
        );
        FlatStats {
            max_depth: depth,
            ..FlatStats::default()
        }
        .merge(a)
        .merge(b)
    }

    /// Sequential flatten; primitives are packed from the start of `slot.ids`
    /// and `written` counts them.
    fn emit_sequential(
        &self,
        id: u32,
        depth: u32,
        slot: FlatSlot<'_>,
        written: &mut usize,
    ) -> FlatStats {
        let node = self.arena[id as usize];
        if node.leaf() {
            let first = *written;
            let mut end = first;
            write_leaf_ids(self.arena, self.refs, id, slot.ids, &mut end);
            // The same original primitive can reach this leaf through different
            // spatial fragments. Intersect it only once, using the union box.
            let ids = &mut slot.ids[first..end];
            ids.sort_unstable();
            let mut count = 0;
            for read in 0..ids.len() {
                if count == 0 || ids[read] != ids[count - 1] {
                    ids[count] = ids[read];
                    count += 1;
                }
            }
            *written = first + count;
            *slot.node = BvhNode::leaf(
                node.bounds.min.into(),
                node.bounds.max.into(),
                slot.id_base + first as u32,
                count as u32,
            );
            slot.terms[0] = node.bounds.area() * count as f64 * self.cfg.intersect_cost as f64;
            return FlatStats {
                max_depth: depth,
                leaf_count: 1,
                max_leaf_size: count as u32,
            };
        }
        let left_size = self.arena[node.children[0] as usize].size;
        let (pair, rest) = slot.pairs.split_at_mut(2);
        let (left_node, right_node) = pair.split_at_mut(1);
        let (left_pairs, right_pairs) = rest.split_at_mut(left_size as usize - 1);
        let (term, rest) = slot.terms.split_first_mut().unwrap();
        let (left_terms, right_terms) = rest.split_at_mut(left_size as usize);
        *slot.node = BvhNode::interior(
            node.bounds.min.into(),
            node.bounds.max.into(),
            slot.pair_base,
        );
        *term = node.bounds.area() * self.cfg.traversal_cost as f64;
        // Both children pack into the same id run, left first.
        let a = self.emit_sequential(
            node.children[0],
            depth + 1,
            FlatSlot {
                node: &mut left_node[0],
                pairs: left_pairs,
                pair_base: slot.pair_base + 2,
                ids: &mut *slot.ids,
                id_base: slot.id_base,
                terms: left_terms,
            },
            written,
        );
        let b = self.emit_sequential(
            node.children[1],
            depth + 1,
            FlatSlot {
                node: &mut right_node[0],
                pairs: right_pairs,
                pair_base: slot.pair_base + 1 + left_size,
                ids: slot.ids,
                id_base: slot.id_base,
                terms: right_terms,
            },
            written,
        );
        FlatStats {
            max_depth: depth,
            ..FlatStats::default()
        }
        .merge(a)
        .merge(b)
    }
}

/// The buffers `flatten` fills. They are allocated as soon as the tree is
/// built, so that workers with nothing else to do can fault their pages in
/// while the tree is being optimized.
struct FlatBuffers {
    out: Vec<BvhNode>,
    order: Vec<u32>,
    terms: Vec<f64>,
}

impl FlatBuffers {
    fn new(root: &Node) -> Self {
        Self {
            // SAFETY: a `BvhNode` is plain floats and integers, so all-zero
            // bytes are a valid one. Every node is overwritten by `flatten`;
            // the zeros only spare a pass over the buffer.
            out: unsafe { zeroed_vec(root.size as usize) },
            order: vec![0u32; root.count as usize],
            terms: vec![0.0f64; root.size as usize],
        }
    }

    /// Touch every page from jobs of `scope`. Nothing has been written yet,
    /// so the buffers still hold only zeros afterwards.
    fn pretouch<'s>(&'s mut self, scope: &rayon::Scope<'s>) {
        pretouch(scope, &mut self.out, FLAT_PRETOUCH_JOBS);
        pretouch(scope, &mut self.order, 1);
        pretouch(scope, &mut self.terms, 1);
    }

    /// The buffers for the tree as it is now. Optimization may have turned
    /// subtrees into leaves, which only ever shortens the node list; the
    /// buffers then keep their capacity. Anything else starts over.
    fn fit(mut self, root: &Node) -> Self {
        let size = root.size as usize;
        if size > self.out.len() || root.count as usize != self.order.len() {
            return Self::new(root);
        }
        self.out.truncate(size);
        self.terms.truncate(size);
        self
    }
}

/// Flatten into sibling-pair depth-first order, in parallel and in one pass.
///
/// Every arena node records how many flattened nodes and references its
/// subtree holds, so each subtree's output ranges are known before it is
/// visited and disjoint subtrees can be written concurrently.
fn flatten(
    cfg: &BinSah,
    arena: &[Node],
    refs: &[Reference],
    buffers: FlatBuffers,
) -> (Vec<BvhNode>, Vec<u32>, BuildStats) {
    let root = arena[0];
    let FlatBuffers {
        mut out,
        mut order,
        mut terms,
    } = buffers.fit(&root);
    let flattener = Flattener {
        cfg,
        arena,
        refs,
        gaps: std::sync::Mutex::new(Vec::new()),
    };
    let (root_node, pairs) = out.split_first_mut().unwrap();
    let flat = flattener.emit(
        0,
        0,
        FlatSlot {
            node: root_node,
            pairs,
            pair_base: 1,
            ids: &mut order,
            id_base: 0,
            terms: &mut terms,
        },
    );
    let mut gaps = flattener.gaps.into_inner().unwrap();
    if !gaps.is_empty() {
        // Close the gaps: slide later primitives down and rebase the leaves
        // that point past each gap.
        gaps.sort_unstable_by_key(|gap| gap.end);
        let mut shift = 0u32;
        let mut shifts = Vec::with_capacity(gaps.len());
        for (i, gap) in gaps.iter().enumerate() {
            shift += gap.removed;
            shifts.push(shift);
            let from = (gap.end + gap.removed) as usize;
            let to = gaps
                .get(i + 1)
                .map_or(order.len(), |next| next.end as usize);
            order.copy_within(from..to, from - shift as usize);
        }
        order.truncate(order.len() - shift as usize);
        out.par_iter_mut().for_each(|node| {
            if node.is_leaf() {
                // Gaps whose end is at or before this leaf's first primitive.
                let passed = gaps.partition_point(|gap| gap.end <= node.idx());
                if passed > 0 {
                    *node = BvhNode::leaf(
                        node.min(),
                        node.max(),
                        node.idx() - shifts[passed - 1],
                        node.amt(),
                    );
                }
            }
        });
    }
    let mut stats = BuildStats {
        max_depth: flat.max_depth,
        leaf_count: flat.leaf_count,
        max_leaf_size: flat.max_leaf_size,
        ..BuildStats::default()
    };
    // Sum in visit order: floating-point addition is not associative, and the
    // reported cost should not depend on how the work was divided.
    let mut cost = 0.0;
    for term in &terms {
        cost += term;
    }
    debug_assert!(stats.max_depth <= cfg.max_depth);
    debug_assert!(stats.max_leaf_size <= cfg.max_leaf);
    stats.node_count = out.len() as u32;
    stats.avg_leaf_size = order.len() as f32 / stats.leaf_count as f32;
    stats.sah_cost = normalized_cost(cost, arena[0].bounds.area());
    (out, order, stats)
}

// Optional sequential subtree reinsertion. Call after treelet passes, before flatten.
// Root children are not removed and insertion above root is excluded, retaining root 0.
// `search_budget` caps popped candidate nodes per source; passes=0 disables the pass.
#[derive(Clone, Copy)]
struct ReinsertionEntry {
    lower_bound: f64,
    inherited: f64,
    node: u32,
    depth: u32,
}
impl PartialEq for ReinsertionEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for ReinsertionEntry {}
impl PartialOrd for ReinsertionEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ReinsertionEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lower_bound
            .total_cmp(&self.lower_bound)
            .then_with(|| other.node.cmp(&self.node))
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.inherited.total_cmp(&self.inherited))
    }
}

fn reinsertion_replace_child(nodes: &mut [Node], parent: u32, old: u32, new: u32) {
    let children = &mut nodes[parent as usize].children;
    let side = if children[0] == old {
        0
    } else {
        assert_eq!(children[1], old);
        1
    };
    children[side] = new;
}

fn reinsertion_refit_path(cfg: &BinSah, nodes: &mut [Node], parents: &[u32], mut id: u32) {
    while id != NONE {
        refit(cfg, nodes, id as usize);
        id = parents[id as usize];
    }
}

fn reinsertion_entry(
    cfg: &BinSah,
    nodes: &[Node],
    source: Bounds,
    node: u32,
    depth: u32,
    inherited: f64,
) -> ReinsertionEntry {
    let target = nodes[node as usize];
    let merged_area = target.bounds.union(source).area();
    let direct = merged_area;
    let descendant = (merged_area - target.bounds.area()).max(0.0) + source.area();
    let area_bound = if target.leaf() {
        direct
    } else {
        direct.min(descendant)
    };
    ReinsertionEntry {
        lower_bound: inherited + cfg.traversal_cost as f64 * area_bound,
        inherited,
        node,
        depth,
    }
}

fn optimize_reinsertions(
    cfg: &BinSah,
    nodes: &mut [Node],
    passes: u32,
    search_budget: usize,
) -> u32 {
    if passes == 0 || search_budget == 0 || nodes[0].leaf() {
        return 0;
    }
    let mut parents = vec![NONE; nodes.len()];
    let mut active = Vec::new();
    let mut pending = vec![0u32];
    while let Some(id) = pending.pop() {
        active.push(id);
        if !nodes[id as usize].leaf() {
            for child in nodes[id as usize].children {
                parents[child as usize] = id;
                pending.push(child);
            }
        }
    }
    // Hidden source trees underneath collapsed leaves never enter `active`.
    // Tighten every live interior first, including when treelets were disabled,
    // so removing and restoring a subtree starts from consistently refit costs.
    for &id in active.iter().rev() {
        refit(cfg, nodes, id as usize);
    }
    let mut queue = std::collections::BinaryHeap::new();
    let mut accepted = 0u32;
    for _ in 0..passes {
        active.sort_unstable_by(|&a, &b| {
            nodes[b as usize]
                .bounds
                .area()
                .total_cmp(&nodes[a as usize].bounds.area())
                .then(a.cmp(&b))
        });
        let mut changed = false;
        for &source_id in &active {
            let parent = parents[source_id as usize];
            if source_id == 0 || parent == NONE || parent == 0 {
                continue;
            }
            let grandparent = parents[parent as usize];
            let saved_parent = nodes[parent as usize];
            let sibling = if saved_parent.children[0] == source_id {
                saved_parent.children[1]
            } else {
                saved_parent.children[0]
            };
            let source = nodes[source_id as usize];
            let before = nodes[0].cost;
            let required = before * (1.0 - 1e-12);

            // Materialize removal so every search bound uses the actual remaining tree.
            reinsertion_replace_child(nodes, grandparent, parent, sibling);
            parents[sibling as usize] = grandparent;
            parents[parent as usize] = NONE;
            parents[source_id as usize] = NONE;
            reinsertion_refit_path(cfg, nodes, &parents, grandparent);
            let mut best_increment = required - nodes[0].cost - source.cost;
            let mut target = NONE;
            queue.clear();
            if best_increment > 0.0 {
                queue.push(reinsertion_entry(cfg, nodes, source.bounds, 0, 0, 0.0));
            }
            for _ in 0..search_budget {
                let Some(entry) = queue.pop() else {
                    break;
                };
                if entry.lower_bound >= best_increment {
                    break;
                }
                // Deeper targets cannot accommodate this source either.
                if entry.depth + 1 + source.height as u32 > cfg.max_depth {
                    continue;
                }
                let node = nodes[entry.node as usize];
                let merged_area = node.bounds.union(source.bounds).area();
                let insertion = entry.inherited + cfg.traversal_cost as f64 * merged_area;
                if entry.node != 0
                    && entry.depth + 1 + source.height.max(node.height) as u32 <= cfg.max_depth
                    && insertion < best_increment
                {
                    best_increment = insertion;
                    target = entry.node;
                }
                if !node.leaf() {
                    let inherited = entry.inherited
                        + cfg.traversal_cost as f64 * (merged_area - node.bounds.area()).max(0.0);
                    for child in node.children {
                        let child = reinsertion_entry(
                            cfg,
                            nodes,
                            source.bounds,
                            child,
                            entry.depth + 1,
                            inherited,
                        );
                        if child.lower_bound < best_increment {
                            queue.push(child);
                        }
                    }
                }
            }
            let mut committed = false;
            if target != NONE {
                let target_parent = parents[target as usize];
                reinsertion_replace_child(nodes, target_parent, target, parent);
                parents[parent as usize] = target_parent;
                parents[source_id as usize] = parent;
                parents[target as usize] = parent;
                nodes[parent as usize].children = [source_id, target];
                nodes[parent as usize].collapsed = false;
                reinsertion_refit_path(cfg, nodes, &parents, parent);
                // Independently verify actual full-tree cost and height after mutation.
                if nodes[0].cost < required && nodes[0].height as u32 <= cfg.max_depth {
                    accepted = accepted.saturating_add(1);
                    changed = true;
                    committed = true;
                } else {
                    // Undo insertion before restoring the original source parent.
                    reinsertion_replace_child(nodes, target_parent, parent, target);
                    parents[target as usize] = target_parent;
                    parents[parent as usize] = NONE;
                    parents[source_id as usize] = NONE;
                    reinsertion_refit_path(cfg, nodes, &parents, target_parent);
                }
            }
            if !committed {
                reinsertion_replace_child(nodes, grandparent, sibling, parent);
                nodes[parent as usize] = saved_parent;
                parents[parent as usize] = grandparent;
                parents[sibling as usize] = parent;
                parents[source_id as usize] = parent;
                reinsertion_refit_path(cfg, nodes, &parents, grandparent);
                debug_assert_eq!(nodes[0].cost, before);
            }
        }
        if !changed {
            break;
        }
    }
    accepted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AVec3, Au32};
    use glam::{DVec3, Vec3};

    #[test]
    fn reinsertion_improves_cross_grouped_tree_and_preserves_collapsed_sources() {
        let cfg = BinSah::default();
        let bounds = |x: f32| Bounds {
            min: Vec3A::new(x, 0.0, 0.0),
            max: Vec3A::new(x + 1.0, 1.0, 1.0),
        };
        let mut nodes = vec![Node::EMPTY; 9];
        for (id, x) in [
            (3, 0.0),
            (4, 100.0),
            (5, 0.2),
            (6, 100.2),
            (7, 0.0),
            (8, 0.0),
        ] {
            nodes[id] = Node {
                bounds: bounds(x),
                count: 1,
                cost: bounds(x).area(),
                ..Node::EMPTY
            };
        }
        nodes[3].children = [7, 8];
        nodes[3].collapsed = true;
        nodes[3].count = 2;
        nodes[3].cost *= 2.0;
        nodes[0].children = [1, 2];
        nodes[1].children = [3, 4];
        nodes[2].children = [5, 6];
        for id in [1, 2, 0] {
            refit(&cfg, &mut nodes, id);
        }
        let before = nodes[0].cost;
        let hidden = nodes[7..].to_vec();
        let moves = optimize_reinsertions(&cfg, &mut nodes, 3, 256);
        assert!(moves > 0);
        assert!(nodes[0].cost < before);
        let mut seen = vec![false; nodes.len()];
        let mut todo = vec![(0usize, 0)];
        while let Some((id, depth)) = todo.pop() {
            assert!(!seen[id]);
            seen[id] = true;
            assert!(depth <= cfg.max_depth);
            if !nodes[id].leaf() {
                for child in nodes[id].children {
                    todo.push((child as usize, depth + 1));
                }
            }
        }
        assert!(seen[..7].iter().all(|v| *v));
        assert!(seen[7..].iter().all(|v| !*v));
        for (old, new) in hidden.iter().zip(&nodes[7..]) {
            assert_eq!(old.bounds.min, new.bounds.min);
            assert_eq!(old.bounds.max, new.bounds.max);
            assert_eq!(old.children, new.children);
            assert_eq!(old.count, new.count);
            assert_eq!(old.cost, new.cost);
        }
    }

    #[test]
    fn reinsertion_and_exhaustive_presets_preserve_hits_and_depth() {
        let mut observed_moves = false;
        for seed in [79, 813] {
            for kind in [0, 2, 3] {
                let input = corpus(seed, 193, kind, 1.0);
                for cfg in [
                    BinSah {
                        object_bins: 4,
                        exact_threshold: 0,
                        optimization_passes: 0,
                        reinsertion_passes: 2,
                        max_depth: 6,
                        ..BinSah::default()
                    },
                    BinSah {
                        max_depth: 6,
                        ..BinSah::exhaustive()
                    },
                ] {
                    let mut out = input.clone();
                    let (nodes, stats) = cfg
                        .try_build_with_stats(&mut out, &[Material::default()])
                        .unwrap();
                    observed_moves |= stats.reinserted_subtrees > 0;
                    assert!(stats.sah_cost <= stats.sah_cost_before_optimization * (1.0 + 1e-12));
                    assert!(
                        stats.max_depth <= cfg.max_depth && stats.max_leaf_size <= cfg.max_leaf
                    );
                    validate(&nodes, &out, &input, cfg.policy != SplitPolicy::Object);
                    parity(&nodes, &out, &input, seed);
                }
            }
        }
        assert!(
            observed_moves,
            "public build pipeline did not execute any successful reinsertions"
        );
    }

    #[test]
    fn spatial_reinsertion_is_deterministic_across_thread_counts() {
        let input = corpus(13, 337, 3, 1.0);
        let cfg = BinSah {
            parallel_threshold: 32,
            reinsertion_passes: 2,
            ..BinSah::spatial()
        };
        let build = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut out = input.clone();
                    let (nodes, _) = cfg
                        .try_build_with_stats(&mut out, &[Material::default()])
                        .unwrap();
                    (nodes, out)
                })
        };
        let (a, at) = build(1);
        let (b, bt) = build(4);
        assert!(same(&a, &b));
        assert_eq!(at, bt);
    }

    #[test]
    fn spatial_fragments_cover_vertices_and_barycentric_samples() {
        for scale in [1e-30, 1.0, 1e30] {
            let input = corpus(193, 137, 3, scale);
            let mut out = input.clone();
            let cfg = BinSah {
                policy: SplitPolicy::Spatial {
                    alpha: 0.0,
                    budget: 1.0,
                },
                ..BinSah::default()
            };
            let (nodes, _) = cfg
                .try_build_with_stats(&mut out, &[Material::default()])
                .unwrap();
            let mut coverage = vec![Vec::new(); input.len()];
            for node in nodes.iter().filter(|node| node.is_leaf()) {
                for t in &out[node.idx() as usize..(node.idx() + node.amt()) as usize] {
                    coverage[t.normals[0].0.x as usize]
                        .push((node.min().as_dvec3(), node.max().as_dvec3()));
                }
            }
            for (id, t) in input.iter().enumerate() {
                let [a, b, c] = t.vertices.map(|p| p.0.as_dvec3());
                let covered = |p: DVec3| {
                    coverage[id]
                        .iter()
                        .any(|&(min, max)| min.cmple(p).all() && max.cmpge(p).all())
                };
                for p in [a, b, c] {
                    assert!(covered(p), "lost vertex of primitive {id} at scale {scale}");
                }
                for i in 0..16 {
                    for j in 0..16 - i {
                        let u = (i as f64 + 0.25) / 16.0;
                        let v = (j as f64 + 0.25) / 16.0;
                        let p = a * (1.0 - u - v) + b * u + c * v;
                        assert!(
                            covered(p),
                            "lost fragment of primitive {id} at scale {scale}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn clipping_planes_through_vertices_do_not_grow_duplicate_corners() {
        let t = triangle([Vec3::ZERO, Vec3::X, Vec3::Y], 0, 0);
        let bounds = Bounds {
            min: Vec3A::ZERO,
            max: Vec3A::ONE,
        };
        let mut polygon = Polygon::reference(&t, bounds);
        for _ in 0..32 {
            for axis in 0..3 {
                polygon = polygon.clip(axis, 0.0, false).clip(axis, 1.0, true);
                assert!(polygon.len <= 3);
            }
        }
        assert_eq!(polygon.len, 3);
    }

    #[test]
    fn sphere_bounds_round_outward_and_bad_radius_is_rejected() {
        let mut t = triangle([Vec3::ONE, Vec3::splat(2.0f32.powi(-25)), Vec3::ZERO], 0, 0);
        t.is_sphere = Au32(1);
        let r = reference_from_triangle(0, &t, None).unwrap();
        let radius = t.vertices[1].0.x as f64;
        assert!(r.bounds().min.x as f64 <= 1.0 - radius);
        assert!(r.bounds().max.x as f64 >= 1.0 + radius);
        for radius in [-1.0, f32::NAN, f32::INFINITY] {
            t.vertices[1].0.x = radius;
            assert!(matches!(
                reference_from_triangle(0, &t, None),
                Err(BuildError::InvalidPrimitive { .. })
            ));
        }
    }

    #[test]
    fn constrained_depth_always_respects_maximum_leaf_size() {
        for depth in 0..7 {
            let count = 3usize << depth;
            let mut input = corpus(991, count, 6, 1.0);
            let cfg = BinSah {
                max_leaf: 3,
                max_depth: depth,
                ..BinSah::default()
            };
            let (_, stats) = cfg
                .try_build_with_stats(&mut input, &[Material::default()])
                .unwrap();
            assert!(stats.max_leaf_size <= 3);
            assert!(stats.max_depth <= depth);
            input.push(input[0]);
            assert!(matches!(
                cfg.try_build_with_stats(&mut input, &[Material::default()]),
                Err(BuildError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn exact_sweeps_use_same_tied_fragment_order_when_committed() {
        let refs = [
            Reference::new(
                Bounds {
                    min: Vec3A::new(-1.0, 0.0, 0.0),
                    max: Vec3A::new(1.0, 2.0, 2.0),
                },
                0,
                SPLITTABLE,
            ),
            Reference::new(
                Bounds {
                    min: Vec3A::new(-1.0, -2.0, -2.0),
                    max: Vec3A::new(1.0, 0.0, 0.0),
                },
                0,
                SPLITTABLE,
            ),
            Reference::new(
                Bounds {
                    min: Vec3A::new(-2.0, -2.0, -2.0),
                    max: Vec3A::new(2.0, 2.0, 2.0),
                },
                0,
                SPLITTABLE,
            ),
        ];
        assert_ne!(compare_refs(&refs[0], &refs[1], 0), Ordering::Equal);
        let split = find_object_split(&BinSah::default(), &refs).unwrap();
        let mut committed = refs;
        committed.sort_unstable_by(|a, b| compare_refs(a, b, split.axis));
        let cost = reference_bounds(&committed[..split.position]).area() * split.position as f64
            + reference_bounds(&committed[split.position..]).area()
                * (refs.len() - split.position) as f64;
        assert_eq!(cost, split.cost);
    }

    #[test]
    fn missing_material_data_disables_spatial_duplication() {
        let input = corpus(3, 241, 3, 1.0);
        let mut out = input.clone();
        let (nodes, stats) = BinSah::spatial().build_with_stats(&mut out);
        assert_eq!(stats.duplicated_refs, 0);
        assert_eq!(stats.reference_budget, 0);
        validate(&nodes, &out, &input, false);
        let mut materials = vec![Material::default()];
        materials[0].spec_trans.0 = 1.0;
        let (_, stats) = BinSah::spatial()
            .try_build_with_stats(&mut out, &materials)
            .unwrap();
        assert_eq!(stats.duplicated_refs, 0);
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
        }
        fn f(&mut self) -> f32 {
            (self.next() >> 8) as f32 / 16777216.0
        }
        fn v(&mut self) -> Vec3 {
            Vec3::new(self.f(), self.f(), self.f()) * 2.0 - Vec3::ONE
        }
    }
    fn triangle(v: [Vec3; 3], id: usize, material: u32) -> Triangle {
        Triangle {
            material_index: Au32(material),
            vertices: v.map(AVec3),
            normals: [AVec3(Vec3::new(id as f32, 1.0, -1.0)); 3],
            ..Triangle::default()
        }
    }
    fn corpus(seed: u64, n: usize, kind: usize, scale: f32) -> Vec<Triangle> {
        let mut r = Rng(seed.max(1));
        (0..n)
            .map(|i| {
                let mut c = r.v();
                let mut e = r.v() * 0.06;
                let mut f = r.v() * 0.06;
                match kind {
                    1 => {
                        c = Vec3::ZERO;
                        e = r.v();
                        f = -e;
                    }
                    2 => {
                        c = Vec3::new((i % 4) as f32 * 4.0, 0.0, 0.0) + r.v() * 0.02;
                    }
                    3 => {
                        e.x *= 100.0;
                        f.y *= 100.0;
                    }
                    4 => {
                        c.z = 0.0;
                        e.z = 0.0;
                        f.z = 0.0;
                    }
                    5 => {
                        c = Vec3::splat(1.0);
                        e = Vec3::ZERO;
                        f = Vec3::ZERO;
                    }
                    6 => {
                        c = Vec3::new(2.0f32.powi((i % 100) as i32 - 50), 0.0, 0.0);
                        e = Vec3::Y * c.x * 0.125;
                        f = Vec3::Z * c.x * 0.125;
                    }
                    _ => {}
                }
                triangle([(c - e) * scale, (c + e) * scale, (c + f) * scale], i, 0)
            })
            .collect()
    }
    fn validate(nodes: &[BvhNode], out: &[Triangle], input: &[Triangle], spatial: bool) {
        assert!(!nodes.is_empty());
        let mut visited = vec![false; nodes.len()];
        let mut covered = vec![false; out.len()];
        let mut multiplicity = vec![0; input.len()];
        let mut stack = vec![(0usize, 0usize)];
        while let Some((i, depth)) = stack.pop() {
            assert!(i < nodes.len(), "bad node {i}");
            assert!(!visited[i], "cycle or shared child {i}");
            visited[i] = true;
            assert!(depth <= 64, "shader stack depth exceeded: {depth}");
            let node = nodes[i];
            assert!(node.min().is_finite() && node.max().is_finite());
            assert!(node.min().cmple(node.max()).all());
            if node.is_leaf() {
                let lo = node.idx() as usize;
                let hi = lo + node.amt() as usize;
                assert!(hi <= out.len());
                for j in lo..hi {
                    assert!(!covered[j], "overlapping leaf intervals");
                    covered[j] = true;
                    let t = out[j];
                    let id = t.normals[0].0.x as usize;
                    assert!(id < input.len());
                    assert_eq!(t, input[id], "triangle payload changed");
                    multiplicity[id] += 1;
                    if !spatial {
                        assert!(node.min().cmple(t.min_bound()).all());
                        assert!(node.max().cmpge(t.max_bound()).all());
                    }
                }
            } else {
                let left = node.idx() as usize;
                assert!(left + 1 < nodes.len());
                for child in [left, left + 1] {
                    assert!(
                        node.min().cmple(nodes[child].min()).all(),
                        "child escapes parent"
                    );
                    assert!(
                        node.max().cmpge(nodes[child].max()).all(),
                        "child escapes parent"
                    );
                    stack.push((child, depth + 1));
                }
            }
        }
        assert!(visited.iter().all(|x| *x), "unreachable nodes");
        assert!(covered.iter().all(|x| *x), "unreferenced output triangle");
        assert!(
            multiplicity
                .iter()
                .all(|n| if spatial { *n >= 1 } else { *n == 1 })
        );
    }
    fn triangle_hit(t: &Triangle, o: DVec3, d: DVec3) -> f64 {
        let a = t.vertices[0].0.as_dvec3();
        let e = t.vertices[1].0.as_dvec3() - a;
        let f = t.vertices[2].0.as_dvec3() - a;
        let p = d.cross(f);
        let det = e.dot(p);
        if det == 0.0 {
            return f64::INFINITY;
        }
        let q = o - a;
        let u = q.dot(p) / det;
        if !(0.0..=1.0).contains(&u) {
            return f64::INFINITY;
        }
        let cross = q.cross(e);
        let v = d.dot(cross) / det;
        if v < 0.0 || u + v > 1.0 {
            return f64::INFINITY;
        }
        let dist = f.dot(cross) / det;
        if dist > 0.0 { dist } else { f64::INFINITY }
    }
    fn aabb_distance(n: &BvhNode, o: DVec3, d: DVec3) -> f64 {
        let mut near = f64::NEG_INFINITY;
        let mut far = f64::INFINITY;
        for axis in 0..3 {
            let a = n.min()[axis] as f64;
            let b = n.max()[axis] as f64;
            if d[axis] == 0.0 {
                if o[axis] < a || o[axis] > b {
                    return f64::INFINITY;
                }
            } else {
                let x = (a - o[axis]) / d[axis];
                let y = (b - o[axis]) / d[axis];
                // Outward interval arithmetic in the test oracle prevents a
                // rounded vertex ray accepted by Moller-Trumbore from being
                // rejected by a few ulps of independent slab arithmetic.
                let error = 16.0 * f64::EPSILON * x.abs().max(y.abs());
                near = near.max(x.min(y) - error);
                far = far.min(x.max(y) + error);
            }
        }
        if near <= far && far > 0.0 {
            near
        } else {
            f64::INFINITY
        }
    }
    fn trace(nodes: &[BvhNode], tris: &[Triangle], o: DVec3, d: DVec3) -> (f64, usize, usize) {
        let mut best = f64::INFINITY;
        let mut stack = vec![0usize];
        let mut visits = 0;
        let mut tests = 0;
        while let Some(idx) = stack.pop() {
            visits += 1;
            let n = nodes[idx];
            if n.is_leaf() {
                for t in &tris[n.idx() as usize..(n.idx() + n.amt()) as usize] {
                    tests += 1;
                    best = best.min(triangle_hit(t, o, d));
                }
            } else {
                // Follow the actual shader's contract: root is never box-tested.
                let left = n.idx() as usize;
                let dl = aabb_distance(&nodes[left], o, d);
                let dr = aabb_distance(&nodes[left + 1], o, d);
                if dl < dr {
                    if dr < best {
                        stack.push(left + 1);
                    }
                    if dl < best {
                        stack.push(left);
                    }
                } else {
                    if dl < best {
                        stack.push(left);
                    }
                    if dr < best {
                        stack.push(left + 1);
                    }
                }
            }
        }
        (best, visits, tests)
    }
    fn parity(nodes: &[BvhNode], out: &[Triangle], input: &[Triangle], seed: u64) {
        let mut r = Rng(seed.max(1));
        for i in 0..900 {
            let t = &input[i % input.len()];
            let a = t.vertices[0].0.as_dvec3();
            let b = t.vertices[1].0.as_dvec3();
            let c = t.vertices[2].0.as_dvec3();
            let center = (a + b + c) / 3.0;
            let scale = (b - a)
                .length()
                .max((c - a).length())
                .max(center.length() * 0.01)
                .max(1e-35);
            let offset = r.v().as_dvec3() * scale * 4.0;
            let o = center + offset;
            let d = match i % 9 {
                0 => DVec3::X,
                1 => -DVec3::Y,
                2 => DVec3::Z,
                _ => -offset,
            };
            let expected = input
                .iter()
                .map(|t| triangle_hit(t, o, d))
                .fold(f64::INFINITY, f64::min);
            let (actual, _, _) = trace(nodes, out, o, d);
            assert_eq!(
                actual.is_finite(),
                expected.is_finite(),
                "hit/miss mismatch ray {i} o={o:?} d={d:?}"
            );
            if expected.is_finite() {
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-8 + f64::MIN_POSITIVE,
                    "closest-hit mismatch {actual} vs {expected}"
                );
            }
        }
    }
    fn same(a: &[BvhNode], b: &[BvhNode]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                x.idx() == y.idx()
                    && x.amt() == y.amt()
                    && x.min().to_array().map(f32::to_bits) == y.min().to_array().map(f32::to_bits)
                    && x.max().to_array().map(f32::to_bits) == y.max().to_array().map(f32::to_bits)
            })
    }
    /// `bin_sah_hq` with the same settings: the builder this one must match.
    fn reference_builder(cfg: &BinSah) -> super::super::bin_sah_hq::BinSah {
        use super::super::bin_sah_hq as hq;
        hq::BinSah {
            policy: match cfg.policy {
                SplitPolicy::Object => hq::SplitPolicy::Object,
                SplitPolicy::Spatial { alpha, budget } => hq::SplitPolicy::Spatial { alpha, budget },
            },
            traversal_cost: cfg.traversal_cost,
            intersect_cost: cfg.intersect_cost,
            min_leaf: cfg.min_leaf,
            max_leaf: cfg.max_leaf,
            object_bins: cfg.object_bins,
            spatial_bins: cfg.spatial_bins,
            exact_threshold: cfg.exact_threshold,
            optimization_passes: cfg.optimization_passes,
            treelet_size: cfg.treelet_size,
            reinsertion_passes: cfg.reinsertion_passes,
            reinsertion_search_budget: cfg.reinsertion_search_budget,
            max_depth: cfg.max_depth,
            parallel_threshold: cfg.parallel_threshold,
        }
    }

    /// Build with this builder and with `bin_sah_hq`, and require the same
    /// nodes bit for bit, the same triangle order and the same statistics.
    fn assert_matches_reference(cfg: &BinSah, input: &[Triangle], what: &str) {
        let materials = [Material::default()];
        let (mut ours, mut theirs) = (input.to_vec(), input.to_vec());
        let built = cfg.try_build_with_stats(&mut ours, &materials);
        let expected = reference_builder(cfg).try_build_with_stats(&mut theirs, &materials);
        match (built, expected) {
            (Ok((nodes, stats)), Ok((expected_nodes, expected))) => {
                assert!(same(&nodes, &expected_nodes), "{what}: nodes differ");
                assert!(ours == theirs, "{what}: triangle order differs");
                assert_eq!(stats.sah_cost.to_bits(), expected.sah_cost.to_bits(), "{what}");
                assert_eq!(
                    stats.sah_cost_before_optimization.to_bits(),
                    expected.sah_cost_before_optimization.to_bits(),
                    "{what}"
                );
                assert_eq!(
                    (
                        stats.node_count,
                        stats.leaf_count,
                        stats.max_depth,
                        stats.max_leaf_size,
                        stats.duplicated_refs,
                        stats.reference_budget,
                        stats.optimized_treelets,
                        stats.reinserted_subtrees,
                    ),
                    (
                        expected.node_count,
                        expected.leaf_count,
                        expected.max_depth,
                        expected.max_leaf_size,
                        expected.duplicated_refs,
                        expected.reference_budget,
                        expected.optimized_treelets,
                        expected.reinserted_subtrees,
                    ),
                    "{what}"
                );
            }
            (Err(_), Err(_)) => assert!(ours == theirs, "{what}: a failed build changed its input"),
            (built, expected) => panic!(
                "{what}: this builder {} and the reference {}",
                if built.is_ok() { "succeeded" } else { "failed" },
                if expected.is_ok() { "succeeded" } else { "failed" },
            ),
        }
    }

    /// Triangles on a coarse lattice around the origin: many exact ties, and
    /// zeros of both signs.
    fn lattice(seed: u64, n: usize) -> Vec<Triangle> {
        let mut r = Rng(seed.max(1));
        let mut coordinate = move || match r.next() % 7 {
            0 => -0.0,
            1 => 0.0,
            2 => -1.0,
            3 => 1.0,
            4 => -0.5,
            5 => 0.5,
            _ => 2.0,
        };
        (0..n)
            .map(|i| {
                let v = [(); 3].map(|_| Vec3::new(coordinate(), coordinate(), coordinate()));
                triangle(v, i, 0)
            })
            .collect()
    }

    fn presets() -> [(&'static str, BinSah); 4] {
        [
            ("fast", BinSah::fast()),
            ("default", BinSah::default()),
            ("spatial", BinSah::spatial()),
            ("exhaustive", BinSah::exhaustive()),
        ]
    }

    #[test]
    fn reference_packs_bounds_id_and_flags() {
        let bounds = Bounds {
            min: Vec3A::new(-0.0, f32::MIN_POSITIVE, -3.5),
            max: Vec3A::new(0.0, 1.0e30, -3.5),
        };
        for id in [0, 1, 0xFFFF, 0x1_0000, 0x1234_5678, u32::MAX / 2, u32::MAX - 1, u32::MAX] {
            for flags in [0, SPLITTABLE, LEFT, SPLITTABLE | LEFT] {
                let r = Reference::new(bounds, id, flags);
                assert_eq!((r.id(), r.flags()), (id, flags));
                let bits = |v: Vec3A| v.to_array().map(f32::to_bits);
                assert_eq!(bits(r.bounds().min), bits(bounds.min));
                assert_eq!(bits(r.bounds().max), bits(bounds.max));
            }
        }
        assert_eq!(std::mem::size_of::<Reference>(), 32);
    }

    #[test]
    fn matches_reference_builder_on_small_corpora() {
        for (name, cfg) in presets() {
            for kind in 0..7 {
                for (seed, n) in [(3, 1), (5, 2), (7, 3), (11, 9), (13, 64), (17, 65), (19, 137), (23, 1000)] {
                    let input = corpus(seed, n, kind, 1.0);
                    assert_matches_reference(&cfg, &input, &format!("{name}, kind {kind}, {n} triangles"));
                }
            }
            for (seed, n) in [(29, 5), (31, 200), (37, 1500)] {
                let input = lattice(seed, n);
                assert_matches_reference(&cfg, &input, &format!("{name}, lattice, {n} triangles"));
            }
        }
    }

    #[test]
    fn matches_reference_builder_with_unusual_settings() {
        let input = [corpus(41, 700, 0, 1.0), corpus(43, 700, 3, 1.0), lattice(47, 700)];
        let settings = [
            BinSah { object_bins: 2, ..BinSah::default() },
            BinSah { object_bins: 64, spatial_bins: 256, ..BinSah::spatial() },
            BinSah { exact_threshold: 0, ..BinSah::default() },
            BinSah { exact_threshold: usize::MAX, ..BinSah::spatial() },
            BinSah { min_leaf: 4, max_leaf: 4, ..BinSah::default() },
            BinSah { max_leaf: 1, optimization_passes: 5, ..BinSah::default() },
            BinSah { treelet_size: 2, ..BinSah::default() },
            BinSah { treelet_size: 5, max_depth: 12, ..BinSah::default() },
            BinSah { max_depth: 10, max_leaf: 8, ..BinSah::spatial() },
            BinSah { traversal_cost: 0.25, intersect_cost: 3.0, ..BinSah::default() },
            BinSah { parallel_threshold: 2, reinsertion_passes: 2, ..BinSah::default() },
            BinSah { reinsertion_passes: 1, reinsertion_search_budget: 7, ..BinSah::spatial() },
        ];
        for (i, cfg) in settings.iter().enumerate() {
            for (j, input) in input.iter().enumerate() {
                assert_matches_reference(cfg, input, &format!("settings {i}, input {j}"));
            }
        }
    }

    /// Inputs large enough for the staged partition of the top of the tree,
    /// with and without streaming stores, on pools of different sizes.
    #[test]
    fn matches_reference_builder_through_the_parallel_stages() {
        let cases = [
            ("uniform", corpus(53, 2 * SCAN_PARALLEL + 77, 0, 1.0), BinSah::default()),
            ("clustered", corpus(59, SCAN_PARALLEL + 1, 2, 1.0), BinSah::default()),
            ("flat", corpus(61, 3 * SCAN_PARALLEL, 4, 1.0), BinSah::fast()),
            ("coincident", corpus(67, SCAN_PARALLEL + 5, 5, 1.0), BinSah::default()),
            ("lattice", lattice(71, 2 * SCAN_PARALLEL), BinSah::default()),
            ("long", corpus(73, SCAN_PARALLEL + 300, 3, 1.0), BinSah::spatial()),
            ("streamed", corpus(79, 4 * STREAM_MIN + 11, 0, 1.0), BinSah::default()),
        ];
        for threads in [1, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for (name, input, cfg) in &cases {
                pool.install(|| {
                    assert_matches_reference(cfg, input, &format!("{name}, {threads} threads"));
                });
            }
        }
    }

    #[test]
    fn randomized_topology_and_closest_hits() {
        for kind in 0..7 {
            for seed in [11, 37, 881] {
                let input = corpus(seed, 137, kind, 1.0);
                let mut out = input.clone();
                let (nodes, _) = BinSah::default().build_with_stats(&mut out);
                validate(&nodes, &out, &input, false);
                parity(&nodes, &out, &input, seed);
            }
        }
    }
    #[test]
    fn scale_extremes_remain_finite_and_conservative() {
        for scale in [1e-30, 1e-15, 1.0, 1e15, 1e30] {
            let input = corpus(93, 159, 3, scale);
            let mut out = input.clone();
            let (nodes, _) = BinSah::default().build_with_stats(&mut out);
            validate(&nodes, &out, &input, false);
            parity(&nodes, &out, &input, 43);
        }
    }
    #[test]
    fn deterministic_parallel_partition_and_optimization() {
        let input = corpus(31, 33001, 2, 1.0);
        let mut cfg = BinSah::default();
        cfg.parallel_threshold = 64;
        let build = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut out = input.clone();
                    let (nodes, _) = cfg.build_with_stats(&mut out);
                    (nodes, out)
                })
        };
        let (a, at) = build(1);
        let (b, bt) = build(4);
        assert!(same(&a, &b), "thread count changes BVH");
        assert_eq!(at, bt, "thread count changes triangle order");
        validate(&a, &at, &input, false);
    }
    #[test]
    fn spatial_conservativeness_and_emitter_identity() {
        let mut input = corpus(871, 173, 3, 1.0);
        for (i, t) in input.iter_mut().enumerate() {
            t.material_index = Au32((i % 5 == 0) as u32);
        }
        let mut materials = vec![Material::default(); 2];
        materials[1].emission = AVec3(Vec3::splat(4.0));
        let mut cfg = BinSah::default();
        cfg.policy = SplitPolicy::Spatial {
            alpha: 0.0,
            budget: 0.8,
        };
        cfg.parallel_threshold = 64;
        let build = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut out = input.clone();
                    let (nodes, _) = cfg.try_build_with_stats(&mut out, &materials).unwrap();
                    (nodes, out)
                })
        };
        let (nodes, out) = build(1);
        let (other, other_out) = build(4);
        validate(&nodes, &out, &input, true);
        parity(&nodes, &out, &input, 73);
        for (i, t) in input
            .iter()
            .enumerate()
            .filter(|(_, t)| t.material_index.0 == 1)
        {
            assert_eq!(
                out.iter().filter(|o| o.normals[0].0.x == i as f32).count(),
                1,
                "duplicated emissive triangle {t:?}"
            );
        }
        assert!(
            out.len() <= input.len() + (input.len() as f32 * 0.8).floor() as usize,
            "spatial reference budget exceeded"
        );
        assert!(same(&nodes, &other));
        assert_eq!(out, other_out);
    }
    #[test]
    fn exact_small_roots_and_depth_limit() {
        for n in [1, 2, 3, 8, 17, 63, 129] {
            let input = corpus(31, n, 5, 1.0);
            let mut out = input.clone();
            let (nodes, _) = BinSah::default().build_with_stats(&mut out);
            validate(&nodes, &out, &input, false);
        }
        let input = corpus(71, 191, 6, 1.0);
        let mut cfg = BinSah::default();
        cfg.max_depth = 5;
        let mut out = input.clone();
        let (nodes, stats) = cfg.build_with_stats(&mut out);
        assert!(stats.max_depth <= 5);
        validate(&nodes, &out, &input, false);
    }
    #[test]
    fn reject_nonfinite_transactionally() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut tris = corpus(10, 16, 0, 1.0);
            tris[7].vertices[1].0.z = invalid;
            let before: Vec<_> = tris
                .iter()
                .map(|t| t.vertices.map(|v| v.0.to_array().map(f32::to_bits)))
                .collect();
            assert!(matches!(
                BinSah::default().try_build_with_stats(&mut tris, &[Material::default()]),
                Err(BuildError::InvalidPrimitive { index: 7, .. })
            ));
            let after: Vec<_> = tris
                .iter()
                .map(|t| t.vertices.map(|v| v.0.to_array().map(f32::to_bits)))
                .collect();
            assert_eq!(before, after);
        }
    }

    #[test]
    fn invalid_configuration_and_empty_input_are_errors() {
        let valid = BinSah::default();
        let cases = [
            BinSah {
                traversal_cost: f32::NAN,
                ..valid
            },
            BinSah {
                traversal_cost: -1.0,
                ..valid
            },
            BinSah {
                intersect_cost: 0.0,
                ..valid
            },
            BinSah {
                intersect_cost: f32::INFINITY,
                ..valid
            },
            BinSah {
                min_leaf: 0,
                ..valid
            },
            BinSah {
                min_leaf: 9,
                max_leaf: 8,
                ..valid
            },
            BinSah {
                object_bins: 0,
                ..valid
            },
            BinSah {
                spatial_bins: 0,
                ..valid
            },
            BinSah {
                max_depth: 65,
                ..valid
            },
            BinSah {
                policy: SplitPolicy::Spatial {
                    alpha: f32::NAN,
                    budget: 0.3,
                },
                ..valid
            },
            BinSah {
                policy: SplitPolicy::Spatial {
                    alpha: 0.0,
                    budget: -1.0,
                },
                ..valid
            },
        ];
        for cfg in cases {
            let mut tris = corpus(29, 13, 0, 1.0);
            let original = tris.clone();
            assert!(
                cfg.try_build_with_stats(&mut tris, &[Material::default()])
                    .is_err(),
                "{cfg:?}"
            );
            assert_eq!(tris, original);
        }
        assert!(valid.try_build_with_stats(&mut Vec::new(), &[]).is_err());
    }
    #[test]
    fn treelet_optimization_never_increases_reported_sah() {
        for seed in [7, 79, 811] {
            let input = corpus(seed, 311, 2, 1.0);
            let mut out = input.clone();
            let (nodes, stats) = BinSah::default().build_with_stats(&mut out);
            assert!(stats.sah_cost.is_finite());
            assert!(stats.sah_cost <= stats.sah_cost_before_optimization * (1.0 + 1e-12));
            validate(&nodes, &out, &input, false);
            parity(&nodes, &out, &input, seed);
        }
    }
    #[test]
    fn textured_emitters_and_spheres_are_never_duplicated() {
        let mut input = corpus(177, 211, 3, 1.0);
        let mut materials = vec![Material::default(); 3];
        materials[1].emission = AVec3(Vec3::splat(2.0));
        materials[2].emission_tex = Au32(0);
        for (i, t) in input.iter_mut().enumerate() {
            t.material_index = Au32((i % 3) as u32);
            if i % 17 == 0 {
                t.is_sphere = Au32(1);
                t.vertices = [
                    AVec3(Vec3::ZERO),
                    AVec3(Vec3::splat(1.5)),
                    AVec3(Vec3::ZERO),
                ];
            }
        }
        let cfg = BinSah {
            policy: SplitPolicy::Spatial {
                alpha: 0.0,
                budget: 1.0,
            },
            ..BinSah::default()
        };
        let mut out = input.clone();
        let (nodes, _) = cfg.try_build_with_stats(&mut out, &materials).unwrap();
        validate(&nodes, &out, &input, true);
        for (id, t) in input
            .iter()
            .enumerate()
            .filter(|(_, t)| t.material_index.0 != 0 || t.is_sphere.0 != 0)
        {
            assert_eq!(
                out.iter().filter(|o| o.normals[0].0.x == id as f32).count(),
                1
            );
            for n in nodes.iter().filter(|n| n.is_leaf()) {
                let contains = out[n.idx() as usize..(n.idx() + n.amt()) as usize]
                    .iter()
                    .any(|o| o.normals[0].0.x == id as f32);
                if contains {
                    assert!(n.min().cmple(t.min_bound()).all());
                    assert!(n.max().cmpge(t.max_bound()).all());
                }
            }
        }
    }
    #[test]
    fn spatial_mode_actually_exercises_duplicate_references() {
        let cfg = BinSah {
            policy: SplitPolicy::Spatial {
                alpha: 0.0,
                budget: 1.0,
            },
            ..BinSah::default()
        };
        let mut observed = false;
        for seed in [3, 11, 79] {
            let input = corpus(seed, 241, 3, 1.0);
            let mut out = input.clone();
            let (nodes, stats) = cfg
                .try_build_with_stats(&mut out, &[Material::default()])
                .unwrap();
            observed |= stats.duplicated_refs > 0;
            assert_eq!(stats.duplicated_refs as usize, out.len() - input.len());
            validate(&nodes, &out, &input, true);
            parity(&nodes, &out, &input, seed);
        }
        assert!(
            observed,
            "spatial fixtures never exercised reference duplication"
        );
    }
    #[test]
    fn same_sign_extreme_centroids_do_not_overflow() {
        let base = f32::MAX * 0.75;
        let span = f32::MAX * 0.01;
        let input: Vec<_> = (0..33)
            .map(|i| {
                let p = Vec3::splat(base) - Vec3::X * (i as f32 * span);
                triangle([p, p + Vec3::Y * span, p + Vec3::Z * span], i, 0)
            })
            .collect();
        let mut out = input.clone();
        let (nodes, stats) = BinSah::default().build_with_stats(&mut out);
        assert!(stats.sah_cost.is_finite());
        validate(&nodes, &out, &input, false);
    }

    #[test]
    fn spatial_clipping_preserves_edge_hits_at_small_and_large_scales() {
        let cfg = BinSah {
            policy: SplitPolicy::Spatial {
                alpha: 0.0,
                budget: 1.0,
            },
            ..BinSah::default()
        };
        for scale in [1e-25, 1.0, 1e25] {
            let input = corpus(819, 89, 3, scale);
            let mut out = input.clone();
            let (nodes, _) = cfg
                .try_build_with_stats(&mut out, &[Material::default()])
                .unwrap();
            validate(&nodes, &out, &input, true);
            for t in &input {
                let a = t.vertices[0].0.as_dvec3();
                let b = t.vertices[1].0.as_dvec3();
                let c = t.vertices[2].0.as_dvec3();
                let normal = (b - a).cross(c - a).normalize_or_zero();
                let span = (b - a).length().max((c - a).length());
                if normal == DVec3::ZERO || span == 0.0 {
                    continue;
                }
                for edge in [(a, b), (b, c), (c, a)] {
                    for blend in [0.0, 0.125, 0.5, 0.875, 1.0] {
                        let target = edge.0 * (1.0 - blend) + edge.1 * blend;
                        let o = target + normal * span;
                        let d = -normal * span;
                        let expected = input
                            .iter()
                            .map(|t| triangle_hit(t, o, d))
                            .fold(f64::INFINITY, f64::min);
                        let (actual, _, _) = trace(&nodes, &out, o, d);
                        assert_eq!(
                            actual.is_finite(),
                            expected.is_finite(),
                            "edge hit lost at scale {scale}"
                        );
                        if expected.is_finite() {
                            assert!(
                                (actual - expected).abs()
                                    <= expected.abs() * 1e-8 + f64::MIN_POSITIVE,
                                "edge closest mismatch scale={scale} actual={actual} expected={expected} tri={} o={o:?} d={d:?} blend={blend}",
                                t.normals[0].0.x
                            );
                        }
                    }
                }
            }
        }
    }
}
