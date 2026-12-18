// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
// ASTRA TEST
//! Quality-oriented binary BVH construction for this renderer.
//!
//! This file is deliberately self-contained and not registered in `mod.rs`.
//! To opt in later, declare `pub mod bin_sah_hq;` in `bvh_based/mod.rs` and use
//! `bin_sah_hq::BinSah` where the accelerator is selected. No shader, dependency,
//! material, or node-format change is required. `BinSah::default()` preserves
//! one copy of every primitive. `BinSah::spatial()` enables bounded duplication
//! when material information is supplied through `Accelerator::build` or
//! `try_build_with_stats`. `BinSah::exhaustive()` spends substantially more CPU
//! time on full object sweeps and fine spatial bins for offline construction.
//!
//! # Design and research
//!
//! There is no universally best BVH: build latency, memory, ray distribution,
//! primitive intersection cost and the traversal kernel all matter. The target
//! here is a static-scene, traversal-quality-oriented BVH2 compatible with the
//! existing 32-byte nodes. The implementation combines these techniques:
//!
//! * All-axis binned SAH with tight primitive bounds, prefix/suffix sweeps and
//!   exactly matching histogram/partition predicates [1, 2]. The default uses
//!   32 bins; this is a tunable engineering choice, not a universal optimum.
//! * Exact centroid-order sweeps below a configurable threshold, including
//!   equal-centroid candidates. Forced splits retain a valid SAH partition;
//!   balanced median partitioning is reserved for degeneracy or depth limits.
//! * Optional SBVH: polygon clipping against each reference box and spatial
//!   slab, overlap gating, greedy reference unsplitting, and a final actual-cost
//!   comparison against the object alternative [3]. A deterministic hard quota
//!   bounds duplication. The quota is an explicit resource policy; the original
//!   SBVH paper did not prescribe a universal 30% hard limit.
//! * Bottom-up, seven-frontier-subtree dynamic programming [4]. Each treelet
//!   searches every binary grouping of its fixed frontier, retains only strict
//!   SAH improvements, and checks the shader depth limit before committing.
//!   Additional passes expose different neighborhoods. Small subtrees may
//!   collapse into leaves when the same SAH model prefers it.
//! * Optional sequential subtree reinsertion [5, 6] after treelets: remove a
//!   subtree, refit the remaining tree, search insertion targets with bounded
//!   best-first branch-and-bound, and verify the actual full-tree cost before
//!   accepting. A final treelet pass cleans up successful insertions. Root
//!   children are not removed and insertion above the root is excluded; these
//!   restrictions retain root index zero without relocating source subtrees.
//! * Disjoint, capacity-partitioned mutable slices for Rayon construction [8].
//!   No raw-pointer arenas, uninitialized vectors, unsafe trait implementations,
//!   atomic node allocators, or scheduling-dependent duplication budgets.
//! * Double-precision centroid mapping and SAH arithmetic, explicit finite-input
//!   validation, conservative outward-rounded clipping, bounded depth, and
//!   deterministic tie breaks. GPU bounds remain single precision.
//!
//! Reinsertion can escape neighborhoods that a bounded treelet cannot [5, 6],
//! but its bounded searches still do not establish global optimality. Wide,
//! compressed, oriented-box, hardware-RT and packet-triangle BVHs need changes
//! to this renderer's traversal/data contract and are outside this file.
//! Full object sweeps are exact over centroid-order candidates, not all possible
//! primitive partitions; spatial binning is also an approximation. The treelet
//! DP keeps one cost/height pair per subset; depth rejection is conservative,
//! not an exhaustive search of every height-constrained alternative.
//!
//! Lower SAH does not establish higher GPU throughput [7]. Compare build time,
//! reference memory, actual box/triangle tests and GPU timings on primary,
//! shadow and diffuse rays. `traversal_cost` means a complete interior visit
//! (including BOTH child box tests); `intersect_cost` means one scalar primitive
//! test. These defaults are uncalibrated relative costs, not measured timings.
//! No CPU SIMD packet rounding is applied to the renderer's scalar leaf loop.
//!
//! # Repository-specific contracts
//!
//! Root index is zero. Interior `amt == 0` nodes address adjacent children at
//! `idx` and `idx + 1`. Positive-count leaves address contiguous full `Triangle`
//! records. Final nodes use sibling-pair depth-first order; a sibling root is
//! adjacent to its sibling, so an entire subtree is not necessarily contiguous.
//! Depth is counted from root zero; every node must stay within the limit of 64.
//!
//! Empty input is an error: `hit_meshes` does not test the root box before
//! following its children, and the shader has no empty-leaf encoding. A single
//! inverted interior root would read past the node buffer. The fallible API
//! reports this explicitly; the infallible convenience/trait methods panic.
//!
//! Spatial splitting never duplicates sphere records, emissive materials,
//! emission-textured materials, or materials with transmission. In particular,
//! `Scene::build_lights` must see exactly one record per emitter. When materials
//! are absent, all references are protected and spatial splitting is disabled.
//! Full primitive records are preserved, including normals, UVs and material
//! indices. Reordering still invalidates external primitive indices, just as it
//! does for the original builder. Callers must build light tables afterward.
//! The builder supports sphere bounds; it does not change the existing shader's
//! primitive intersection dispatch. Float-extreme input can be built safely,
//! but this does not make the shader's float intersection arithmetic robust.
//!
//! Working storage is O(N + quota), plus task-local splitting scratch and the
//! final buffers. Reserved holes trade memory for safe, deterministic parallel
//! writes. Topology optimization is sequential; parallelism is concentrated in
//! primitive preprocessing, large-node binning, tree construction and reorder.
//! Input triangles are replaced only after successful construction/flattening.
//!
//! # Validation and measured tradeoffs
//!
//! The 21 in-file tests cover randomized closest-hit parity, direct barycentric
//! fragment coverage, edge/vertex rays, primitive payload/identity, protected
//! materials, finite extreme scales, coincident geometry, sphere rounding,
//! invalid-input atomicity, depth/leaf limits, exact-sort ties, nonincreasing
//! optimization costs, reinsertion rollback/topology, and deterministic output
//! across one/four Rayon workers (including chunk-parallel binning).
//! An isolated rustc harness compiled this file with the repository's actual
//! Triangle, Material and BvhNode modules plus cached dependencies. All 28
//! checks passed, including seven external checks; a second build enabled
//! debug assertions and overflow checks. The renderer/shader build was not run.
//! Once the module is registered, its unit tests run through `cargo test --lib
//! bin_sah_hq::tests`. Test slab arithmetic is deliberately conservative in f64
//! so independently rounded edge rays do not masquerade as clipping failures.
//!
//! Geometry-only measurements on a Ryzen 9 5900X, Windows, rustc
//! 1.99.0-nightly (2026-07-21), opt-level=3/thin LTO/codegen-units=1:
//!
//! | Scene / builder | Build ms | SAH | References | Node visits | Triangle tests |
//! | --- | ---: | ---: | ---: | ---: | ---: |
//! | Sponza / existing spatial | 166 | 62.918 | 340947 | 168914 | 24250 |
//! | Sponza / default | 351 | 67.275 | 262267 | 284008 | 50477 |
//! | Sponza / spatial | 1553 | 59.394 | 317186 | 164395 | 25566 |
//! | Sponza / exhaustive | 10706 | 57.199 | 340629 | 163726 | 24896 |
//! | Dragon / existing spatial | 358 | 42.667 | 968086 | 195515 | 29783 |
//! | Dragon / default | 1207 | 43.610 | 871198 | 202228 | 30498 |
//! | Dragon / spatial | 4460 | 42.100 | 979816 | 194383 | 29632 |
//! | Dragon / exhaustive | 29772 | 41.196 | 1125488 | 193206 | 28720 |
//!
//! Inputs were `scenes/sponza/Sponza.gltf` (262267 triangles, node scale
//! applied) and `scenes/nice/data/stanford_dragon_fullres.obj` (871198).
//! All geometry used opaque default materials. Each row used the same 5000
//! f64 closest-hit rays per scene: triangle `(i * 7919) % N`, target at its
//! centroid, origin at target + 2 * Rng(71).v(), direction target - origin.
//! `Rng` is the deterministic xorshift generator in the tests below. Traversal
//! followed the shader's near-first order and unconditional root visit.
//! Build times are single-run diagnostics, not a statistical timing study.
//! The existing spatial builder varied slightly between Sponza runs; its
//! shared atomic duplication quota can change the tree with task scheduling.
//!
//! Exhaustive SAH improved 9.09% on Sponza and 3.45% on Dragon versus the
//! existing spatial builder. Combined visits + triangle tests fell 2.35% and
//! 1.50%, respectively, but these operations do not have equal GPU cost.
//! Reinsertion alone lowered SAH on both scenes while slightly INCREASING
//! Dragon's sampled combined work (0.045%). The much higher offline build cost
//! and possible reference-memory increase are real tradeoffs. Default is an
//! object-only preset and should be compared to the original object builder;
//! spatial/exhaustive are the counterparts to the scene's spatial selection.
//! GPU throughput and rendered-image parity have not been measured.
//! Separately, the first 128 of those rays per scene were checked against full
//! brute-force intersection of the original geometry for default, spatial and
//! exhaustive presets: all 768 closest-hit comparisons passed (1e-8 relative
//! distance tolerance). This validates sampled geometry hits, not GPU timing.
//!
//! # Primary sources
//!
//! [1] Ingo Wald (2007), On Fast Construction of SAH-based Bounding Volume
//! Hierarchies: <https://www.sci.utah.edu/~wald/Publications/2007/ParallelBVHBuild/fastbuild.pdf>.
//! [2] Intel/RenderKit, Embree binning and builder implementation:
//! <https://github.com/RenderKit/embree/blob/master/kernels/builders/heuristic_binning.h>
//! and <https://github.com/RenderKit/embree/blob/master/kernels/builders/bvh_builder_sah.h>.
//! [3] Stich, Friedrich, Dietrich (2009), Spatial Splits in Bounding Volume
//! Hierarchies: <https://www.nvidia.com/docs/io/77714/sbvh.pdf>.
//! [4] Karras, Aila (2013), Fast Parallel Construction of High-Quality Bounding
//! Volume Hierarchies:
//! <https://research.nvidia.com/sites/default/files/pubs/2013-07_Fast-Parallel-Construction/karras2013hpg_paper.pdf>.
//! [5] Bittner, Hapala, Havran (2013), Fast Insertion-Based Optimization of
//! Bounding Volume Hierarchies:
//! <https://dcgi.fel.cvut.cz/home/bittner/publications/cgf-r2.pdf>.
//! [6] Meister, Bittner (2018), Parallel Reinsertion for Bounding Volume Hierarchy
//! Optimization: <https://meistdan.github.io/publications/prbvh/paper.pdf>.
//! [7] Aila, Karras, Laine (2013), On Quality Metrics of Bounding Volume
//! Hierarchies:
//! <https://research.nvidia.com/sites/default/files/pubs/2013-09_On-Quality-Metrics/aila2013hpg_paper.pdf>.
//! [8] Rayon 1.12, `join` and disjoint slice recursion:
//! <https://docs.rs/rayon/1.12.0/rayon/fn.join.html>.
//! These techniques are independently implemented here; source implementations
//! are references rather than vendored code.

use std::{cmp::Ordering, fmt, time::Instant};

use glam::{Vec3, Vec3A};
use rayon::prelude::*;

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
const BIN_CHUNK: usize = 16 * 1024;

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
            .unwrap_or_else(|e| panic!("bin_sah_hq: {e}"))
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
        let start = Instant::now();
        self.validate(triangles.len())?;
        if triangles.len() > (u32::MAX as usize).div_ceil(2) {
            return Err(BuildError::IndexOverflow);
        }
        // Indexed parallel collection fixes output/error order across pools.
        let checked: Vec<Result<Reference, BuildError>> = triangles
            .par_iter()
            .enumerate()
            .map(|(id, triangle)| reference_from_triangle(id, triangle, materials))
            .collect();
        let mut refs: Vec<Reference> = checked.into_iter().collect::<Result<_, _>>()?;
        let original_count = refs.len();
        let eligible = refs.iter().any(|r| r.flags & SPLITTABLE != 0);
        let budget = match self.policy {
            SplitPolicy::Spatial { budget, .. } if eligible => {
                (original_count as f64 * budget as f64).floor() as usize
            }
            _ => 0,
        };
        let capacity = original_count
            .checked_add(budget)
            .ok_or(BuildError::IndexOverflow)?;
        let node_capacity = capacity
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(BuildError::IndexOverflow)?;
        let root_bounds = reference_bounds(&refs);
        refs.resize(capacity, Reference::EMPTY);
        let mut arena = vec![Node::EMPTY; node_capacity];
        let ctx = Context {
            cfg: self,
            triangles,
            root_area: root_bounds.area(),
        };
        build_subtree(&ctx, &mut arena, 0, &mut refs, 0, original_count, 0);
        let before = normalized_cost(arena[0].cost, root_bounds.area());
        let mut optimized_treelets = 0u32;
        for _ in 0..self.optimization_passes {
            let changes = optimize_pass(self, &mut arena);
            optimized_treelets = optimized_treelets.saturating_add(changes);
            if changes == 0 {
                break;
            }
        }
        let reinserted_subtrees = optimize_reinsertions(
            self,
            &mut arena,
            self.reinsertion_passes,
            self.reinsertion_search_budget,
        );
        if reinserted_subtrees > 0 && self.optimization_passes > 0 {
            optimized_treelets = optimized_treelets.saturating_add(optimize_pass(self, &mut arena));
        }
        let (nodes, order, mut stats) = flatten(self, &arena, &refs);
        stats.sah_cost_before_optimization = before;
        stats.optimized_treelets = optimized_treelets;
        stats.reinserted_subtrees = reinserted_subtrees;
        stats.input_primitives = original_count as u32;
        stats.duplicated_refs = (order.len() - original_count) as u32;
        stats.reference_budget = budget as u32;
        stats.reserved_working_bytes = (arena.len() * std::mem::size_of::<Node>()
            + refs.len() * std::mem::size_of::<Reference>())
            as u64;
        // Allocate and finish the new buffer before committing the replacement.
        let reordered: Vec<Triangle> = order.par_iter().map(|&id| triangles[id as usize]).collect();
        *triangles = reordered;
        stats.build_seconds = start.elapsed().as_secs_f64();
        Ok((nodes, stats))
    }
}

impl Accelerator for BinSah {
    fn build(&self, triangles: &mut Vec<Triangle>, materials: &mut Vec<Material>) -> Vec<BvhNode> {
        let (nodes, stats) = self
            .try_build_with_stats(triangles, materials)
            .unwrap_or_else(|e| panic!("bin_sah_hq: {e}"));
        log::debug!("bin_sah_hq build: {stats:?}");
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
}

#[derive(Clone, Copy)]
struct Reference {
    bounds: Bounds,
    id: u32,
    flags: u32,
}

impl Reference {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        id: 0,
        flags: 0,
    };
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
        let material =
            materials
                .get(t.material_index.0 as usize)
                .ok_or(BuildError::InvalidMaterial {
                    primitive: id,
                    material: t.material_index.0,
                })?;
        if t.is_sphere.0 == 0
            && material.emission.0 == Vec3::ZERO
            && material.emission_tex.0 == u32::MAX
            && material.spec_trans.0 == 0.0
        {
            flags = SPLITTABLE;
        }
    }
    Ok(Reference {
        bounds,
        id: id as u32,
        flags,
    })
}

fn reference_bounds(refs: &[Reference]) -> Bounds {
    refs.iter().fold(Bounds::EMPTY, |b, r| b.union(r.bounds))
}

#[derive(Clone, Copy)]
struct Node {
    bounds: Bounds,
    children: [u32; 2],
    first: u32,
    count: u32,
    cost: f64,
    height: u16,
    collapsed: bool,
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
    };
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
}

impl Mapping {
    fn centroids(refs: &[Reference], bins: usize) -> Self {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for r in refs {
            for axis in 0..3 {
                let center = r.bounds.center(axis);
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
        Self { min, scale, bins }
    }

    #[inline]
    fn index(self, x: f64, axis: usize) -> usize {
        (((x - self.min[axis]) * self.scale[axis]).max(0.0) as usize).min(self.bins - 1)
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

type ObjectBins = [[Bin; MAX_OBJECT_BINS]; 3];

fn fill_bins(refs: &[Reference], mapping: Mapping) -> ObjectBins {
    let mut bins = [[Bin::EMPTY; MAX_OBJECT_BINS]; 3];
    for r in refs {
        for (axis, bins) in bins.iter_mut().enumerate() {
            bins[mapping.index(r.bounds.center(axis), axis)].add(r.bounds);
        }
    }
    bins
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

fn better_split(cost: f64, left: usize, total: usize, best: Option<ObjectSplit>) -> bool {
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

#[inline(never)]
fn find_object_split(cfg: &BinSah, refs: &[Reference]) -> Option<ObjectSplit> {
    let mapping = Mapping::centroids(refs, cfg.object_bins);
    let mut best = None;
    if refs.len() <= cfg.exact_threshold {
        let mut order: Vec<usize> = (0..refs.len()).collect();
        let mut suffix = vec![Bounds::EMPTY; refs.len()];
        for axis in 0..3 {
            order.sort_unstable_by(|&a, &b| compare_refs(&refs[a], &refs[b], axis));
            let mut right = Bounds::EMPTY;
            for i in (0..refs.len()).rev() {
                right = right.union(refs[order[i]].bounds);
                suffix[i] = right;
            }
            let mut left = Bounds::EMPTY;
            for position in 1..refs.len() {
                left = left.union(refs[order[position - 1]].bounds);
                let cost = left.area() * position as f64
                    + suffix[position].area() * (refs.len() - position) as f64;
                if better_split(cost, position, refs.len(), best) {
                    best = Some(ObjectSplit {
                        axis,
                        position,
                        exact: true,
                        mapping,
                        left_count: position,
                        bounds: [left, suffix[position]],
                        cost,
                    });
                }
            }
        }
        return best;
    }
    let bins = if refs.len() >= cfg.parallel_threshold.max(2 * BIN_CHUNK) {
        refs.par_chunks(BIN_CHUNK)
            .map(|chunk| fill_bins(chunk, mapping))
            .reduce(
                || [[Bin::EMPTY; MAX_OBJECT_BINS]; 3],
                |mut a, b| {
                    for axis in 0..3 {
                        for i in 0..cfg.object_bins {
                            a[axis][i].bounds = a[axis][i].bounds.union(b[axis][i].bounds);
                            a[axis][i].count += b[axis][i].count;
                        }
                    }
                    a
                },
            )
    } else {
        fill_bins(refs, mapping)
    };
    for (axis, bins) in bins.iter().enumerate() {
        let mut suffix = [Bin::EMPTY; MAX_OBJECT_BINS];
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
            if better_split(cost, left.count, refs.len(), best) {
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

fn compare_refs(a: &Reference, b: &Reference, axis: usize) -> Ordering {
    a.bounds
        .center(axis)
        .total_cmp(&b.bounds.center(axis))
        .then(a.id.cmp(&b.id))
        .then_with(|| {
            for axis in 0..3 {
                let order = a.bounds.min[axis]
                    .total_cmp(&b.bounds.min[axis])
                    .then(a.bounds.max[axis].total_cmp(&b.bounds.max[axis]));
                if order != Ordering::Equal {
                    return order;
                }
            }
            Ordering::Equal
        })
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

fn build_subtree(
    ctx: &Context<'_>,
    nodes: &mut [Node],
    node_base: u32,
    refs: &mut [Reference],
    ref_base: u32,
    count: usize,
    depth: u32,
) {
    let cfg = ctx.cfg;
    let bounds = reference_bounds(&refs[..count]);
    let leaf_cost = bounds.area() * count as f64 * cfg.intersect_cost as f64;
    nodes[0] = Node {
        bounds,
        first: ref_base,
        count: count as u32,
        cost: leaf_cost,
        ..Node::EMPTY
    };
    if count <= cfg.min_leaf as usize || depth == cfg.max_depth {
        return;
    }
    let child_limit = cfg.leaf_capacity(cfg.max_depth - depth - 1);
    let object = find_object_split(cfg, &refs[..count]);
    let object_cost = object.map_or(f64::INFINITY, |s| {
        s.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64
    });
    let spare = refs.len() - count;
    let spatial = if spare > 0 {
        find_spatial_partition(ctx, &refs[..count], bounds, object, spare, child_limit)
    } else {
        None
    };
    let (left_count, total) = if let Some(spatial) = spatial {
        let split_cost =
            spatial.cost * cfg.intersect_cost as f64 + bounds.area() * cfg.traversal_cost as f64;
        if count <= cfg.max_leaf as usize && split_cost >= leaf_cost {
            return;
        }
        let total = spatial.refs.len();
        refs[..total].copy_from_slice(&spatial.refs);
        (spatial.left_count, total)
    } else {
        if count <= cfg.max_leaf as usize && object_cost >= leaf_cost {
            return;
        }
        let mid = if let Some(split) =
            object.filter(|s| s.left_count <= child_limit && count - s.left_count <= child_limit)
        {
            if split.exact {
                refs[..count].sort_unstable_by(|a, b| compare_refs(a, b, split.axis));
                split.position
            } else {
                partition(&mut refs[..count], |r| {
                    split.mapping.index(r.bounds.center(split.axis), split.axis) < split.position
                })
            }
        } else {
            let mapping = Mapping::centroids(&refs[..count], cfg.object_bins);
            let axis = (0..3)
                .max_by(|&a, &b| {
                    // A smaller positive scale means a wider centroid interval.
                    let extent = |axis| {
                        if mapping.scale[axis] > 0.0 {
                            1.0 / mapping.scale[axis]
                        } else {
                            0.0
                        }
                    };
                    extent(a).total_cmp(&extent(b)).then_with(|| b.cmp(&a))
                })
                .unwrap();
            let mid = count / 2;
            refs[..count].select_nth_unstable_by(mid, |a, b| compare_refs(a, b, axis));
            mid
        };
        debug_assert!(mid > 0 && mid < count);
        (mid, count)
    };
    let right_count = total - left_count;
    let remaining = refs.len() - total;
    let left_budget = ((remaining as u64 * left_count as u64) / total as u64) as usize;
    let left_capacity = left_count + left_budget;
    // Put the right references after the left child's reserved duplication gap.
    // Only initialized references move, including explicit spare placeholders.
    refs[left_count..total + left_budget].rotate_right(left_budget);
    let (left_refs, right_refs) = refs.split_at_mut(left_capacity);
    let (root, children) = nodes.split_first_mut().unwrap();
    let left_node_capacity = 2 * left_capacity - 1;
    let (left_nodes, right_nodes) = children.split_at_mut(left_node_capacity);
    let left_base = node_base + 1;
    let right_base = left_base + left_node_capacity as u32;
    root.children = [left_base, right_base];
    let mut left_job = || {
        build_subtree(
            ctx,
            left_nodes,
            left_base,
            left_refs,
            ref_base,
            left_count,
            depth + 1,
        )
    };
    let mut right_job = || {
        build_subtree(
            ctx,
            right_nodes,
            right_base,
            right_refs,
            ref_base + left_capacity as u32,
            right_count,
            depth + 1,
        )
    };
    if count >= cfg.parallel_threshold {
        rayon::join(left_job, right_job);
    } else {
        left_job();
        right_job();
    }
    root.count = left_nodes[0].count + right_nodes[0].count;
    root.height = 1 + left_nodes[0].height.max(right_nodes[0].height);
    root.cost =
        bounds.area() * cfg.traversal_cost as f64 + left_nodes[0].cost + right_nodes[0].cost;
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
        for axis in 0..3 {
            p = p.clip(axis, bounds.min[axis] as f64, false);
            p = p.clip(axis, bounds.max[axis] as f64, true);
        }
        p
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

#[derive(Clone, Copy)]
struct SpatialBin {
    bounds: Bounds,
    enter: usize,
    exit: usize,
}

impl SpatialBin {
    const EMPTY: Self = Self {
        bounds: Bounds::EMPTY,
        enter: 0,
        exit: 0,
    };
}

struct SpatialPartition {
    refs: Vec<Reference>,
    left_count: usize,
    cost: f64,
}

#[inline(never)]
fn find_spatial_partition(
    ctx: &Context<'_>,
    refs: &[Reference],
    bounds: Bounds,
    object: Option<ObjectSplit>,
    budget: usize,
    child_limit: usize,
) -> Option<SpatialPartition> {
    let SplitPolicy::Spatial { alpha, .. } = ctx.cfg.policy else {
        return None;
    };
    if ctx.root_area <= 0.0 || !refs.iter().any(|r| r.flags & SPLITTABLE != 0) {
        return None;
    }
    if let Some(object) = object {
        let overlap = object.bounds[0].intersection(object.bounds[1]).area();
        if overlap <= alpha as f64 * ctx.root_area {
            return None;
        }
    }
    let bin_count = ctx.cfg.spatial_bins;
    let mut best: Option<(f64, usize, f64)> = None;
    for axis in 0..3 {
        let min = bounds.min[axis] as f64;
        let extent = bounds.max[axis] as f64 - min;
        if extent <= 0.0 {
            continue;
        }
        let bin_index =
            |x: f64| (((x - min) / extent * bin_count as f64).max(0.0) as usize).min(bin_count - 1);
        // f32 representable planes are shared by evaluation and commit.
        let plane = |i: usize| {
            let t = i as f64 / bin_count as f64;
            ((1.0 - t) * min + t * bounds.max[axis] as f64) as f32 as f64
        };
        let mut bins = [SpatialBin::EMPTY; MAX_SPATIAL_BINS];
        for r in refs {
            if r.flags & SPLITTABLE == 0 {
                let b = bin_index(r.bounds.center(axis));
                bins[b].bounds = bins[b].bounds.union(r.bounds);
                bins[b].enter += 1;
                bins[b].exit += 1;
                continue;
            }
            let polygon = Polygon::reference(&ctx.triangles[r.id as usize], r.bounds);
            let mut first = None;
            let mut last = 0;
            for b in bin_index(r.bounds.min[axis] as f64)..=bin_index(r.bounds.max[axis] as f64) {
                let fragment = polygon
                    .clip(axis, plane(b), false)
                    .clip(axis, plane(b + 1), true)
                    .bounds(r.bounds);
                if fragment.empty() {
                    continue;
                }
                bins[b].bounds = bins[b].bounds.union(fragment);
                first.get_or_insert(b);
                last = b;
            }
            if let Some(first) = first {
                bins[first].enter += 1;
                bins[last].exit += 1;
            } else {
                // Numerical degeneracy: retain the entire reference.
                let b = bin_index(r.bounds.center(axis));
                bins[b].bounds = bins[b].bounds.union(r.bounds);
                bins[b].enter += 1;
                bins[b].exit += 1;
            }
        }
        let mut suffix = [Bin::EMPTY; MAX_SPATIAL_BINS];
        let mut right = Bin::EMPTY;
        for i in (1..bin_count).rev() {
            right.bounds = right.bounds.union(bins[i].bounds);
            right.count += bins[i].exit;
            suffix[i] = right;
        }
        let mut left = Bin::EMPTY;
        for i in 1..bin_count {
            left.bounds = left.bounds.union(bins[i - 1].bounds);
            left.count += bins[i - 1].enter;
            let right = suffix[i];
            let position = plane(i);
            if left.count == 0 || right.count == 0 || position <= min || position >= min + extent {
                continue;
            }
            let cost =
                left.bounds.area() * left.count as f64 + right.bounds.area() * right.count as f64;
            if best.is_none_or(|best| cost < best.0) {
                best = Some((cost, axis, position));
            }
        }
    }
    let (_, axis, plane) = best?;
    let spatial = spatial_partition(ctx, refs, axis, plane, budget)?;
    if spatial.left_count > child_limit || spatial.refs.len() - spatial.left_count > child_limit {
        return None;
    }
    // Binning is an estimate. Unsplitting/rounding can alter costs and counts;
    // only accept the actual partition when it improves the actual alternative.
    if object.is_some_and(|object| spatial.cost >= object.cost) {
        return None;
    }
    Some(spatial)
}

fn spatial_partition(
    ctx: &Context<'_>,
    refs: &[Reference],
    axis: usize,
    plane: f64,
    budget: usize,
) -> Option<SpatialPartition> {
    let mut fragments: Vec<[Bounds; 2]> = Vec::with_capacity(refs.len());
    let mut bounds = [Bounds::EMPTY; 2];
    let mut counts = [0usize; 2];
    let mut duplicates = 0;
    for r in refs {
        let mut pair = [Bounds::EMPTY; 2];
        if r.bounds.max[axis] as f64 <= plane {
            pair[0] = r.bounds;
        } else if r.bounds.min[axis] as f64 >= plane {
            pair[1] = r.bounds;
        } else if r.flags & SPLITTABLE != 0 {
            let polygon = Polygon::reference(&ctx.triangles[r.id as usize], r.bounds);
            pair = [
                polygon.clip(axis, plane, true).bounds(r.bounds),
                polygon.clip(axis, plane, false).bounds(r.bounds),
            ];
            if pair[0].empty() && pair[1].empty() {
                pair[usize::from(r.bounds.center(axis) >= plane)] = r.bounds;
            }
        } else {
            pair[usize::from(r.bounds.center(axis) >= plane)] = r.bounds;
        }
        for side in 0..2 {
            if !pair[side].empty() {
                bounds[side] = bounds[side].union(pair[side]);
                counts[side] += 1;
            }
        }
        if !pair[0].empty() && !pair[1].empty() {
            duplicates += 1;
        }
        fragments.push(pair);
    }
    // Deterministic, greedy SBVH unsplitting. Aggregate boxes may retain stale
    // extrema while removing fragments; this overestimates cost, never coverage.
    for (r, pair) in refs.iter().zip(&mut fragments) {
        if pair[0].empty() || pair[1].empty() {
            continue;
        }
        let duplicate_cost =
            bounds[0].area() * counts[0] as f64 + bounds[1].area() * counts[1] as f64;
        let left_box = bounds[0].union(r.bounds);
        let right_box = bounds[1].union(r.bounds);
        let left_cost = if counts[1] > 1 {
            left_box.area() * counts[0] as f64 + bounds[1].area() * (counts[1] - 1) as f64
        } else {
            f64::INFINITY
        };
        let right_cost = if counts[0] > 1 {
            bounds[0].area() * (counts[0] - 1) as f64 + right_box.area() * counts[1] as f64
        } else {
            f64::INFINITY
        };
        let force = duplicates > budget;
        if left_cost <= right_cost && (left_cost < duplicate_cost || force) && left_cost.is_finite()
        {
            *pair = [r.bounds, Bounds::EMPTY];
            bounds[0] = left_box;
            counts[1] -= 1;
            duplicates -= 1;
        } else if (right_cost < duplicate_cost || force) && right_cost.is_finite() {
            *pair = [Bounds::EMPTY, r.bounds];
            bounds[1] = right_box;
            counts[0] -= 1;
            duplicates -= 1;
        }
    }
    if duplicates > budget || counts.contains(&0) {
        return None;
    }
    let mut out = Vec::with_capacity(refs.len() + duplicates);
    let mut actual = [Bounds::EMPTY; 2];
    for (r, pair) in refs.iter().zip(fragments) {
        for side in 0..2 {
            if pair[side].empty() {
                continue;
            }
            actual[side] = actual[side].union(pair[side]);
            out.push(Reference {
                bounds: pair[side],
                flags: (r.flags & SPLITTABLE) | if side == 0 { LEFT } else { 0 },
                ..*r
            });
        }
    }
    let left_count = partition(&mut out, |r| r.flags & LEFT != 0);
    let cost =
        actual[0].area() * left_count as f64 + actual[1].area() * (out.len() - left_count) as f64;
    Some(SpatialPartition {
        refs: out,
        left_count,
        cost,
    })
}

fn normalized_cost(cost: f64, area: f64) -> f64 {
    if area > 0.0 { cost / area } else { 0.0 }
}

fn refit(cfg: &BinSah, nodes: &mut [Node], id: usize) {
    if nodes[id].leaf() {
        return;
    }
    let [left, right] = nodes[id].children.map(|i| nodes[i as usize]);
    let node = &mut nodes[id];
    node.bounds = left.bounds.union(right.bounds);
    node.count = left.count + right.count;
    node.height = 1 + left.height.max(right.height);
    node.cost = node.bounds.area() * cfg.traversal_cost as f64 + left.cost + right.cost;
}

fn optimize_pass(cfg: &BinSah, nodes: &mut [Node]) -> u32 {
    let mut order = Vec::new();
    let mut stack = vec![(0u32, 0u32)];
    while let Some((id, depth)) = stack.pop() {
        let node = nodes[id as usize];
        if node.leaf() {
            continue;
        }
        order.push((id, depth));
        stack.push((node.children[1], depth + 1));
        stack.push((node.children[0], depth + 1));
    }
    let mut changes = 0;
    for (id, depth) in order.into_iter().rev() {
        refit(cfg, nodes, id as usize);
        if optimize_treelet(cfg, nodes, id, depth) {
            changes += 1;
        }
        let node = &mut nodes[id as usize];
        let leaf_cost = node.bounds.area() * node.count as f64 * cfg.intersect_cost as f64;
        if node.count <= cfg.max_leaf && leaf_cost < node.cost {
            node.collapsed = true;
            node.height = 0;
            node.cost = leaf_cost;
            changes += 1;
        }
    }
    changes
}

#[inline(never)]
fn optimize_treelet(cfg: &BinSah, nodes: &mut [Node], root: u32, depth: u32) -> bool {
    let mut frontier = Vec::with_capacity(MAX_TREELET);
    frontier.extend_from_slice(&nodes[root as usize].children);
    let mut slots = Vec::with_capacity(MAX_TREELET - 1);
    slots.push(root);
    while frontier.len() < cfg.treelet_size {
        let expand = frontier
            .iter()
            .enumerate()
            .filter(|(_, id)| !nodes[**id as usize].leaf())
            .max_by(|(a, ia), (b, ib)| {
                nodes[**ia as usize]
                    .bounds
                    .area()
                    .total_cmp(&nodes[**ib as usize].bounds.area())
                    .then_with(|| b.cmp(a))
            })
            .map(|(i, _)| i);
        let Some(expand) = expand else {
            break;
        };
        let id = frontier[expand];
        slots.push(id);
        frontier[expand] = nodes[id as usize].children[0];
        frontier.push(nodes[id as usize].children[1]);
    }
    if frontier.len() < 3 {
        return false;
    }
    const STATES: usize = 1 << MAX_TREELET;
    let mut boxes = [Bounds::EMPTY; STATES];
    let mut costs = [f64::INFINITY; STATES];
    let mut heights = [0u16; STATES];
    let mut split = [0usize; STATES];
    let end = 1usize << frontier.len();
    for mask in 1..end {
        let bit = 1usize << mask.trailing_zeros();
        let index = mask.trailing_zeros() as usize;
        if mask == bit {
            let node = nodes[frontier[index] as usize];
            boxes[mask] = node.bounds;
            costs[mask] = node.cost;
            heights[mask] = node.height;
            continue;
        }
        boxes[mask] = boxes[mask ^ bit].union(boxes[bit]);
        let traversal = boxes[mask].area() * cfg.traversal_cost as f64;
        let mut subset = (mask - 1) & mask;
        while subset != 0 {
            if subset & bit != 0 {
                let other = mask ^ subset;
                let height = 1 + heights[subset].max(heights[other]);
                let cost = traversal + costs[subset] + costs[other];
                if depth + height as u32 <= cfg.max_depth
                    && (cost < costs[mask] || (cost == costs[mask] && height < heights[mask]))
                {
                    costs[mask] = cost;
                    heights[mask] = height;
                    split[mask] = subset;
                }
            }
            subset = (subset - 1) & mask;
        }
    }
    let full = end - 1;
    if costs[full] >= nodes[root as usize].cost * (1.0 - 1e-12) || !costs[full].is_finite() {
        return false;
    }
    let mut cursor = 0;
    rebuild_treelet(cfg, nodes, &frontier, &slots, &split, full, &mut cursor);
    debug_assert_eq!(cursor, slots.len());
    true
}

fn rebuild_treelet(
    cfg: &BinSah,
    nodes: &mut [Node],
    frontier: &[u32],
    slots: &[u32],
    split: &[usize; 1 << MAX_TREELET],
    mask: usize,
    cursor: &mut usize,
) -> u32 {
    if mask.is_power_of_two() {
        return frontier[mask.trailing_zeros() as usize];
    }
    let id = slots[*cursor];
    *cursor += 1;
    let left = rebuild_treelet(cfg, nodes, frontier, slots, split, split[mask], cursor);
    let right = rebuild_treelet(
        cfg,
        nodes,
        frontier,
        slots,
        split,
        mask ^ split[mask],
        cursor,
    );
    nodes[id as usize].children = [left, right];
    nodes[id as usize].collapsed = false;
    refit(cfg, nodes, id as usize);
    id
}

fn append_leaf_ids(nodes: &[Node], refs: &[Reference], id: u32, order: &mut Vec<u32>) {
    let node = nodes[id as usize];
    if node.children[0] == NONE {
        order.extend(
            refs[node.first as usize..node.first as usize + node.count as usize]
                .iter()
                .map(|r| r.id),
        );
    } else {
        // A collapsed node retains its source subtree solely to gather records.
        append_leaf_ids(nodes, refs, node.children[0], order);
        append_leaf_ids(nodes, refs, node.children[1], order);
    }
}

fn flatten(
    cfg: &BinSah,
    arena: &[Node],
    refs: &[Reference],
) -> (Vec<BvhNode>, Vec<u32>, BuildStats) {
    let mut out = vec![BvhNode::interior(Vec3::ZERO, Vec3::ZERO, 0)];
    let mut order = Vec::with_capacity(arena[0].count as usize);
    let mut stack = vec![(0u32, 0usize, 0u32)];
    let mut stats = BuildStats::default();
    let mut cost = 0.0;
    while let Some((id, dst, depth)) = stack.pop() {
        let node = arena[id as usize];
        stats.max_depth = stats.max_depth.max(depth);
        if node.leaf() {
            let first = order.len();
            append_leaf_ids(arena, refs, id, &mut order);
            // The same original primitive can reach this leaf through different
            // spatial fragments. Intersect it only once, using the union box.
            order[first..].sort_unstable();
            let mut write = first;
            for read in first..order.len() {
                if write == first || order[read] != order[write - 1] {
                    order[write] = order[read];
                    write += 1;
                }
            }
            order.truncate(write);
            let count = order.len() - first;
            out[dst] = BvhNode::leaf(
                node.bounds.min.into(),
                node.bounds.max.into(),
                first as u32,
                count as u32,
            );
            stats.leaf_count += 1;
            stats.max_leaf_size = stats.max_leaf_size.max(count as u32);
            cost += node.bounds.area() * count as f64 * cfg.intersect_cost as f64;
        } else {
            let left = out.len();
            out.push(BvhNode::interior(Vec3::ZERO, Vec3::ZERO, 0));
            out.push(BvhNode::interior(Vec3::ZERO, Vec3::ZERO, 0));
            out[dst] =
                BvhNode::interior(node.bounds.min.into(), node.bounds.max.into(), left as u32);
            cost += node.bounds.area() * cfg.traversal_cost as f64;
            stack.push((node.children[1], left + 1, depth + 1));
            stack.push((node.children[0], left, depth + 1));
        }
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
        assert!(r.bounds.min.x as f64 <= 1.0 - radius);
        assert!(r.bounds.max.x as f64 >= 1.0 + radius);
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
            Reference {
                bounds: Bounds {
                    min: Vec3A::new(-1.0, 0.0, 0.0),
                    max: Vec3A::new(1.0, 2.0, 2.0),
                },
                id: 0,
                flags: SPLITTABLE,
            },
            Reference {
                bounds: Bounds {
                    min: Vec3A::new(-1.0, -2.0, -2.0),
                    max: Vec3A::new(1.0, 0.0, 0.0),
                },
                id: 0,
                flags: SPLITTABLE,
            },
            Reference {
                bounds: Bounds {
                    min: Vec3A::new(-2.0, -2.0, -2.0),
                    max: Vec3A::new(2.0, 2.0, 2.0),
                },
                id: 0,
                flags: SPLITTABLE,
            },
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
