# Build GPU BVH traversal from scratch

You can test the whole idea with two triangles, one ray and a movable light. The first triangle is a pane of glass. The second is a solid wall. **A camera must see the glass. A shadow ray must see through it.** The trick is to decide which triangles each ray is allowed to hit before the GPU searches for them.

This guide builds two implementations of that rule. The first walks a bounding volume hierarchy (BVH) in a compute shader. The second asks Vulkan to build and traverse acceleration structures. Both run on the GPU. They share the same scene, inputs and expected answers, so you can test them against each other.

You need basic vector arithmetic and a way to run a compute shader. For the Vulkan steps, assume you can already create a device, allocate buffers, submit a command buffer and wait for completion. You can do the first four parts on paper or on the CPU. You don't need a window, a camera model, textures or a finished path tracer.

## Build order

| Milestone | What to build | How to tell it works |
| --- | --- | --- |
| [1. The two queries](#1-the-two-queries) | A ray and a two-triangle scene | Predict the answer for each light position |
| [2. A reference intersection](#2-a-reference-intersection) | A loop over every triangle | Recover the exact hit distance and triangle weights |
| [3. A software BVH](#3-a-software-bvh) | Boxes, a flat tree and a stack | Get the same answers while skipping triangles |
| [4. Filtered shadows](#4-filtered-shadows) | A second view of the scene | Remove glass from visibility tests while preserving camera hits |
| [5. Vulkan construction](#5-vulkan-construction) | Geometry, storage, instances and build commands | Bind one top-level structure for both queries |
| [6. Compute queries](#6-compute-queries) | Shader operations and result buffers | Read back the two-triangle answers from the GPU |
| [7. Path tracing](#7-path-tracing) | Shading, finite shadow rays and bounce scheduling | Move the light without changing the camera hit |
| [8. Validation](#8-validation) | Known answers and failure cases | Find an error before it becomes a noisy image |
| [9. Performance](#9-performance) | Controlled timing runs | Separate traversal savings from total render time |

If you already have a correct triangle intersector, read part 1 and jump to part 4. A Vulkan ray query can work without a software tree. The software tree explains what the hardware is accelerating and gives you a fallback.

## 1. The two queries

### A ray is a line with a start and a stop

A point along a ray is `P(t) = O + t D`. The origin `O` is a point, the direction `D` is a nonzero vector, and `t` tells you how far to travel along that vector. Only a chosen interval matters.

Start with unit-length directions. Then `t` is a distance in scene units. With `D = (0, 0, 2)`, the point at depth 6 occurs at `t = 3`. Using a light distance of 6 as the upper bound for that direction would accidentally let geometry as far away as depth 12 cast a shadow.

Use four input fields and two output types.

| Value | Meaning |
| --- | --- |
| `origin, direction` | Two three-component vectors in the same coordinate system as the triangles |
| `tMin, tMax` | Lower and upper limits along the ray |
| Closest result | A miss, or a triangle ID, ray parameter `t` and two interpolation weights `u, v` |
| Shadow result | One Boolean. True means something blocked the light |

For the reference calculations, accept `tMin <= t < tMax`. Use `tMin = 0.0001` and a large finite upper limit such as `1e30` for camera rays. Use a finite segment for a point light. Keep test hits away from the endpoints so floating-point rounding and boundary conventions do not decide the answer.

### A scene you can solve by hand

Make two copies of the following triangle, changing only the value of `z`. Use two-sided intersections and an identity transform. Each copy spans the center of the view.

```text
A = (-1, -1, z)      B = (0, 1, z)      C = (1, -1, z)

Triangle 0     z = 2     glass     spec_trans = 0.85
Triangle 1     z = 6     wall      spec_trans = 0.00

Ray origin     (0, 0, 0)
Ray direction  (0, 0, 1)
```

The material field `spec_trans` describes specular transmission. This renderer uses a binary approximation for direct shadows. A triangle blocks light if `spec_trans <= 0.5`. Exactly 0.5 counts as a blocker. A larger value lets the shadow ray pass. This rule ignores tint, partial attenuation and bending of light through glass. It applies only to visibility.

```text
Side view along the test ray, distances in scene units

             glass                   wall
               │                       │
origin         │       near light      │       far light
  ●────────────│───────────✦───────────│───────────✦──▶ z
  0            2           4           6           8

closest        ● hit glass at 2
shadow to 4                ✓ clear
shadow to 8                            ✕ blocked at 6
```

The two light positions are separate tests. Neither light is a triangle. The three queries deliberately start at the same origin so that only the question and distance limit change. In a rendered image, a shadow ray normally starts on a surface.

| Query | Eligible hits in the interval | Answer |
| --- | --- | --- |
| Closest, long range | Glass at 2, wall at 6 | Triangle 0 at 2 |
| Shadow, light at 4 | Glass passes light, wall lies beyond the light | Clear |
| Shadow, light at 8 | Wall at 6 | Blocked |

**Closest hit** is a minimum search. If you encounter the wall first, you still have to look for a nearer surface. **Occlusion** is an existence test. Once you find any eligible blocker in the segment, the answer is final. This difference determines both the traversal algorithm and the shader flags.

## 2. A reference intersection

Before building a hierarchy, write the slowest implementation you trust. Test every triangle. This gives you an independent way to decide whether a later error comes from the triangle math, the tree, the masks or the GPU bindings.

### Where the ray meets a triangle

Pick vertex A as the origin of a small coordinate system on the triangle. Its basis vectors are `E1 = B − A` and `E2 = C − A`. A point on the triangle has two equivalent descriptions.

```text
O + t D  =  A + u E1 + v E2
         =  (1 − u − v) A + u B + v C
```

The three vertex weights are `1 − u − v`, `u` and `v`. They sum to one. A point is inside the triangle when all three are nonnegative. These are its **barycentric coordinates**. They let you interpolate attributes such as texture coordinates and vertex normals from a compact hit record.

The Möller–Trumbore test solves for the three unknowns using cross products to isolate a direction and dot products to project onto it. The determinant measures how strongly the ray crosses the triangle's plane. A determinant near zero signals a nearly parallel ray or a degenerate triangle. Test its absolute value to keep both faces.

```text
intersectTriangle(ray, A, B, C, limit)
    E1 = B − A
    E2 = C − A
    P  = cross(ray.direction, E2)
    det = dot(E1, P)
    if abs(det) < 1e-8                         return miss

    S = ray.origin − A
    u = dot(S, P) / det
    if u < 0 or u > 1                         return miss

    Q = cross(S, E1)
    v = dot(ray.direction, Q) / det
    if v < 0 or u + v > 1                     return miss

    t = dot(E2, Q) / det
    if t < ray.tMin or t >= limit             return miss
    return (t, u, v)
```

Work through the glass triangle once. You should get the following intermediate values.

```text
E1 = (1, 2, 0)       E2  = (2, 0, 0)
P  = (0, 2, 0)       det = 4
S  = (1, 1, −2)      Q   = (4, −2, 1)

u = 2 / 4 = 0.5      v = 1 / 4 = 0.25      t = 8 / 4 = 2
```

Check the answer two ways. The ray gives `O + 2D = (0, 0, 2)`. The triangle gives `0.25A + 0.5B + 0.25C = (0, 0, 2)`. If the points differ, inspect your cross-product order and which weight belongs to which vertex. The wall gives the same weights at `t = 6`.

The numeric tolerances here suit this small scene. Very small triangles, grazing rays and scenes far from the origin need more careful error handling. Keep the determinant tolerance separate from the distance used to avoid hitting the surface a ray just left.

### Turn the test into two searches

```text
traceAll(ray, kind)
    best = miss
    limit = ray.tMax
    for each triangle i
        h = intersectTriangle(ray, vertices of i, limit)
        if h is a miss                         continue
        if kind is SHADOW
            if material(i).spec_trans <= 0.5   return true
            continue
        best = (i, h.t, h.u, h.v)
        limit = h.t

    if kind is SHADOW                          return false
    return best
```

Run the loop in reverse triangle order. The closest search first finds the wall at 6, tightens its limit to 6, then replaces the wall with glass at 2. The long shadow search can stop at the wall immediately. In the forward order, rejecting the glass must leave the shadow limit untouched. Shrinking it to 2 would hide the wall.

**Checkpoint.** Save these answers. Every later implementation should pass this example before you test a complex scene.

## 3. A software BVH

### Why a box can save work

Suppose a mesh has a million triangles. A brute-force miss still tests a million triangles. If every one lies inside a box and your ray misses that box, one test proves the entire mesh is irrelevant. If the ray enters the box, you still need to find out whether it hits a triangle.

A BVH repeats that idea at smaller scales. Each internal node bounds everything reachable through its children. Each leaf names a small group of triangles. A valid bound may cover empty space. A bound that excludes even a sliver of the geometry can make a real hit disappear.

An **axis-aligned bounding box** (AABB) needs two corners. For a triangle, take the minimum of its three x coordinates, then do the same for y and z. Repeat with maximums for the other corner. To combine two boxes, take componentwise minima of their lower corners and maxima of their upper corners.

```text
                         node 0
                   (-1,-1,2) to (1,1,6)
                     /             \
             node 1                 node 2
       (-1,-1,2) to (1,1,2)    (-1,-1,6) to (1,1,6)
            glass                    wall
```

### Intersect a box by intersecting intervals

A box is the intersection of three slabs. Each slab bounds just one coordinate. Solve for the two times when the ray crosses that slab's planes. A negative direction swaps which plane comes first. The ray is inside the box only during the overlap of all three time intervals and the valid ray interval.

```text
boxEntry(ray, box, limit)
    enter = ray.tMin
    exit  = limit
    for axis in x, y, z
        o = ray.origin[axis]
        d = ray.direction[axis]
        lo, hi = box.min[axis], box.max[axis]
        if d == 0
            if o < lo or o > hi                return miss
            continue

        a = (lo − o) / d
        b = (hi − o) / d
        enter = max(enter, min(a, b))
        exit  = min(exit,  max(a, b))
        if enter > exit                        return miss

    return enter
```

The center ray never moves in x or y. Both coordinates stay inside their slabs, so only z limits its travel. The root accepts the interval [2, 6]. The glass leaf accepts [2, 2]. **Keep equality** in the box test. A flat triangle can have zero thickness on one axis. Rejecting `enter == exit` would remove both triangles in this example.

Two useful counterexamples illustrate why the test works.

- At origin `(2, 0, 0)` the ray is parallel to the x slab and outside it. Reject the root immediately.
- At origin `(0.75, 0.75, 0)` the ray enters both leaf boxes but passes outside both triangles. Only the triangle tests can prove the miss.

For faster traversal you can precompute the reciprocal direction once per ray and multiply instead of dividing at every node. Handle the case where a parallel ray lies exactly on a slab face. A zero displacement times an infinite reciprocal can produce a NaN. Keep the explicit parallel-axis version as your reference.

### Store the tree in two arrays

Use a flat node array and a triangle array ordered by leaf. The following layout uses 32 bytes per node. Each row in the table describes one field within a single node.

| Byte offset | Field | Representation |
| ---: | --- | --- |
| 0 | Lower corner | Three 32-bit floats |
| 12 | Index | One unsigned 32-bit integer |
| 16 | Upper corner | Three 32-bit floats |
| 28 | Count | One unsigned 32-bit integer |

When `count > 0`, the node is a leaf. Read triangles from `index` through `index + count − 1`. When `count == 0`, the two children live at `index` and `index + 1`. Reserve both child slots **before** building either subtree. Otherwise the entire left subtree may end up between the two children.

For the tiny scene the records are `(index, count) = (1, 0), (0, 1), (1, 1)`. Root 0 leads to nodes 1 and 2. Node 1 leads to triangle 0. Node 2 leads to triangle 1. If there are no triangles, handle that case before reading the root. An internal node pointing to itself would loop forever.

### Build a tree that always makes progress

Start with a temporary list of triangle IDs. The centroid of a triangle is `(A + B + C) / 3`. Split along the axis on which centroids cover the largest range. Put half the IDs on each side by rank. A median split keeps shrinking the groups even if many centroids coincide. Break ties by the original ID.

```text
buildAt(slot, ids, depth)
    bounds = union of the triangle boxes for ids
    if length(ids) <= leafTarget or depth == depthLimit
        first = length(orderedTriangles)
        append triangles named by ids to orderedTriangles
        nodes[slot] = leaf(bounds, first, length(ids))
        return

    axis = longest axis of the centroid bounds
    sort ids by (centroid[axis], originalID)
    mid = floor(length(ids) / 2)
    child = reserve two consecutive entries in nodes
    nodes[slot] = interior(bounds, child, 0)
    buildAt(child,     ids before mid, depth + 1)
    buildAt(child + 1, ids from mid,   depth + 1)
```

Reserve slot 0 first, then call `buildAt(0, allIDs, 0)` for a nonempty scene. Use a leaf target of 1 to force the example split. Try 4 for a larger mesh. Keep the original triangle array intact until the reordered array is complete. If another subsystem needs original mesh IDs, append each original ID to a parallel mapping as you emit its triangle.

From here on, **scene ID means the index in the final ordered array**. Use that same order for shading and hardware construction. Building one of them before the reorder is a common cause of correct silhouettes with incorrect materials.

### Improve the split with binned SAH

A median split balances triangle counts. It can still produce child boxes that overlap heavily, causing rays to visit both children. The surface area heuristic (SAH) estimates how much work a split will save. It uses each child's surface area relative to the parent as a rough estimate of how likely a ray is to visit that child.

For a box with side lengths `x, y, z`, its area is `2(xy + yz + zx)`. Let `Ct` be the cost of visiting an internal node and `Ci` the cost of testing a triangle. Start with both costs set to 1.

```text
leaf cost  = Ci × triangle count
split cost = Ct + Ci × (left area × left count + right area × right count)
                        / parent area
```

Our parent has dimensions 2 × 2 × 4 and area 40. Each flat child has area 8. The leaf costs 2. The split costs `1 + (8 + 8) / 40 = 1.4`. SAH favors splitting. A ray aimed straight through both triangles may still visit both boxes. The estimate describes a population of rays.

To choose a split without sorting every axis, try 16 bins per axis.

1. Find the minimum and maximum centroid along the axis. Skip it if the span is zero.
2. Give each triangle a bin using `min(15, floor(16 × (centroid − min) / span))`, clamping to the valid range. Accumulate the count and the union of **whole triangle boxes** in each bin.
3. Sweep from the left, recording the cumulative count and box at each boundary. Sweep from the right for the other side. Empty bins contribute nothing.
4. Evaluate the 15 boundaries, skipping empty sides. Keep the least expensive valid split across all axes.
5. If it beats the leaf cost, partition with the same bin calculation used during scoring. Otherwise emit a leaf. If you require a hard leaf-size limit, fall back to the median when necessary and provision enough depth for that limit. Skip area division when the parent area is zero.

This is an object split. Each triangle goes to one child. A spatial split can instead put references to a straddling triangle on both sides with clipped bounds. That can reduce overlap at the cost of duplicated references. The rest of this guide works with either choice. Start with object splits so each scene ID is easy to follow.

### Walk the tree with a small stack

At an internal node test both child boxes against the current limit. With one hit, descend immediately. With two hits, remember one child and visit the other. The stack holds **unfinished siblings**, one at most per level. A depth cap of 64 edges therefore needs space for 64 siblings, plus one more entry if you store an end marker.

```text
traceTree(ray, kind)
    best = miss
    limit = ray.tMax
    pending = empty stack
    current = root if scene is nonempty, otherwise NONE

    while current != NONE
        node = nodes[current]
        if node is a leaf
            for each scene triangle i in this leaf
                h = intersectTriangle(ray, vertices of i, limit)
                if h is a miss                  continue
                if kind is SHADOW
                    if blocks(i)                return true
                    continue
                best = (i, h.t, h.u, h.v)
                limit = h.t
        else
            L = node.index
            R = L + 1
            left  = boxEntry(ray, nodes[L].bounds, limit)
            right = boxEntry(ray, nodes[R].bounds, limit)
            if both hit
                if kind is CLOSEST and left < right
                    push R onto pending
                    current = L
                else
                    push L onto pending
                    current = R
                continue
            if exactly one hit
                current = the child that hit
                continue

        current = pop pending if nonempty, otherwise NONE

    if kind is SHADOW                           return false
    return best
```

Here `blocks(i)` means the same material test as in the reference loop. The right-hand child wins ties. The shadow search also visits the right child first whenever both hit. Shadow order can affect timing, but any blocker gives the same Boolean answer.

Trace the center ray with the miniature tree.

| Search | First decision at the root | Next action | Result |
| --- | --- | --- | --- |
| Closest | Save node 2, visit node 1 | Glass tightens the limit to 2. The deferred wall fails the shorter triangle test. | Glass |
| Shadow to 4 | Only node 1 intersects the segment | Ignore glass. The stack is empty. | Clear |
| Shadow to 8 | Save node 1, visit node 2 | Wall blocks the ray. Return without popping node 1. | Blocked |

The simple stack saves only node IDs. You can store each deferred entry distance as well and skip that node on pop if a closer hit has made it irrelevant. This trades fewer tests for more per-ray storage. On a GPU many rays run at once, and a larger private stack can increase memory traffic. Measure both versions before choosing one.

**Checkpoint.** Compare the tree with the reference loop using the same final triangle array. Include rays that miss the root, start inside it, hit a flat box, or intersect both child boxes. Check the maximum stack size. Never silently drop a sibling on overflow.

## 4. Filtered shadows

### Move a decision out of the inner loop

The software loop above checks a material after a triangle hit. You can implement the same rule with hardware ray queries. A **candidate** is an intersection on which the shader gets to make a decision. A **committed hit** is an accepted result kept by the query. In the old mixed-scene shadow path the shader kept asking for candidates, reading a triangle ID, looking up the material, and accepting the first blocker. A ray through a stack of glass could require many such decisions.

Ask when that decision becomes knowable. In this scene, the answer depends entirely on the material assigned to a triangle. It is unchanged by the ray origin, direction, hit location and light distance. That lets you classify the triangles once.

For any ray segment, these two questions have the same answer.

1. Does at least one triangle intersect the segment **and** satisfy the blocker rule?
2. Among the triangles that satisfy the blocker rule, does at least one intersect the segment?

The second question allows an acceleration structure to omit every transmissive surface from the shadow search. You can try it on the CPU immediately. Collect the blocking IDs in a list, run the reference shadow loop over just that list and remove the material lookup inside the loop. The answers must stay the same.

This equivalence also tells you where the optimization stops working. A leaf texture with transparent holes may block at one UV coordinate and pass light at another. Classifying its entire triangle as glass would lose the leaf. Keep a per-hit decision for such geometry, or provide a more detailed representation. Colored transmission through multiple layers also needs more than a Boolean result.

### Separate geometry from instances

A **bottom-level acceleration structure** (BLAS) lets the GPU search a collection of geometric primitives. A **top-level acceleration structure** (TLAS) lets it search instances of those collections. An instance references a BLAS and carries a transform, a visibility mask and some metadata. Our triangles already use world coordinates, so both instances use identity transforms.

The full BLAS contains every scene triangle in order. The shadow BLAS contains just blockers. Both can read the same vertex positions at build time. The GPU builds its own internal search structures. It does not consume the 32-byte software nodes from part 3.

```text
                         one TLAS
                       /          \
             instance 0            instance 1
              mask 01               mask 10       (two low bits)
                 │                     │
              full BLAS           shadow BLAS
              /       \                 │
         glass 0     wall 1          wall 1
```

An instance is eligible when `(rayMask & instanceMask) != 0`. The operator compares corresponding bits. A shared 1 is enough. The GPU can reject an ineligible instance before looking for triangle hits inside it. This is Vulkan's [ray mask culling rule](https://docs.vulkan.org/spec/latest/chapters/raytraversal.html).

| Query | Ray bits | Full instance `01` | Shadow instance `10` |
| --- | --- | --- | --- |
| Closest | `01` | `01 & 01 = 01` → visit | `01 & 10 = 00` → skip |
| Shadow | `10` | `10 & 01 = 00` → skip | `10 & 10 = 10` → visit |

The two copies of the wall occupy the same space. Each query sees exactly one copy. A default mask of `0xff` would let both queries see both instances. Glass would cast shadows again and a closest hit could return a primitive number from the wrong list.

### Pack the positions and select the blockers

For a first implementation, expand each triangle into three consecutive vertices. Each vertex consists of three tightly packed 32-bit floats. One triangle takes 36 bytes in this temporary build input. A scene containing `N` triangles has `3N` vertices numbered 0 through `3N − 1`.

```text
vertex number        0     1     2      3     4     5
position             A0    B0    C0     A1    B1    C1
                     └── glass ──┘      └── wall ───┘

full geometry        read consecutive triples from vertex 0
shadow indices       [3, 4, 5]
```

A primitive number is local to a geometry. Wall 1 is primitive 1 in the full geometry and primitive **0** in the shadow geometry. The shadow shader returns a Boolean, so it never needs to translate that number. The closest shader can use its primitive number as a scene ID because it sees one instance with one geometry in scene order. With multiple meshes or geometries, provide a lookup keyed by instance, geometry and local primitive.

```text
prepareScene(triangles, materials)
    if triangles is empty                       return empty scene
    positions = empty list
    blockerIndices = empty list
    for each triangle i in final scene order
        verify that its material exists and its inputs are finite
        append A, B, C to positions
        if materials[triangle i's material ID].spec_trans <= 0.5
            append 3i, 3i + 1, 3i + 2 to blockerIndices

    N = number of triangles
    K = length(blockerIndices) / 3
    full = makeNonindexedBLAS(positions, N)
    if K == N
        return makeTLAS(instance(full, 0x03))
    if K == 0
        return makeTLAS(instance(full, 0x01))

    shadow = makeIndexedBLAS(positions, blockerIndices, K)
    return makeTLAS(instance(full, 0x01), instance(shadow, 0x02))
```

This simple version always collects the index list. To save temporary space, count blockers first and allocate indices only when `0 < K < N`. The second pass then costs time only for mixed scenes.

| Scene | Full instance mask | Second instance | What a shadow ray sees |
| --- | --- | --- | --- |
| All blockers | `0x03` | None | The full scene |
| Mixed | `0x01` | Blockers with mask `0x02` | Just the blockers |
| All glass | `0x01` | None | No eligible instance |
| Empty | None | None | Return clear without issuing a query |

**Checkpoint.** With the light at 4, change glass transmission from 0.85 to 0.5. The blocker count changes from one to two. Rebuild the selection. The full instance now has mask 3, the shadow BLAS disappears and the near light is blocked. The closest result still identifies triangle 0.

## 5. Vulkan construction

The previous section described what to build. This section describes how to get it into GPU memory. Start with one compute queue, one static scene and a single submission for the builds. A queue is an ordered stream of work submitted to the device. A command buffer records that work. A fence lets the CPU wait until a submission finishes.

### Check for support before creating the device

For a Vulkan 1.2 implementation like this renderer, enumerate device extensions and query the feature chain with `vkGetPhysicalDeviceFeatures2`. Enable the supported extensions and features when creating the logical device. Discovering support alone leaves the features disabled.

| Device extension | Feature to enable |
| --- | --- |
| `VK_KHR_acceleration_structure` | `accelerationStructure` |
| `VK_KHR_ray_query` | `rayQuery` |
| `VK_KHR_deferred_host_operations` | Extension dependency |
| Vulkan 1.2 core | `bufferDeviceAddress` |

Use a queue family with compute support. Check the acceleration structure limits and `minAccelerationStructureScratchOffsetAlignment` through `vkGetPhysicalDeviceProperties2`. Verify that the position format supports acceleration structure vertex input. Keep a separate software shader available if the requirements are missing.

An inline ray query lets a compute invocation ask Vulkan for an intersection and then keep running its own shading logic. This design needs neither a dedicated ray tracing pipeline nor a shader binding table. The [Khronos ray tracing guide](https://docs.vulkan.org/guide/latest/extensions/ray_tracing.html) explains how these features fit together.

### Allocate by purpose

A buffer handle identifies a Vulkan object. A device address is the GPU address used to access a buffer or acceleration structure. A descriptor tells a shader which object it can use. Keep those three concepts separate.

The table uses abbreviated buffer usage names. For example, `STORAGE_BUFFER` means `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`. Combine the flags in each row and add transfer flags when copying through staging buffers.

| Resource | Usage for this design | Lifetime |
| --- | --- | --- |
| Packed positions, optional indices, instance records | `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR` and `SHADER_DEVICE_ADDRESS` | Until the build finishes |
| Scratch workspace | `STORAGE_BUFFER` and `SHADER_DEVICE_ADDRESS` | Until the last build using it finishes |
| BLAS and TLAS backing buffers | `ACCELERATION_STRUCTURE_STORAGE_KHR` and `SHADER_DEVICE_ADDRESS` | Until the structures are destroyed |
| Shading triangles, materials, ray input and results | `STORAGE_BUFFER` | Until the final dispatch or readback using them finishes |

For buffers needing device addresses, include `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` in the allocation flags. Bind the allocated memory before asking for its address. A simple implementation uses host-visible, coherent memory for build inputs and device-local memory for backing storage and scratch. Flush CPU writes to noncoherent memory before submission.

Be careful with stride. The shader may keep positions in 16-byte padded fields alongside other attributes. The BLAS input described here is a separate stream with a **12-byte vertex stride**. Describing padded data as tightly packed makes the second vertex start in the previous vertex's padding.

### Describe the geometry before allocating its storage

Create one triangle geometry for each BLAS. Use `VK_FORMAT_R32G32B32_SFLOAT`, position stride 12, `maxVertex = 3N − 1`, no per-geometry transform, and `VK_GEOMETRY_OPAQUE_BIT_KHR`. Use the same position address for both builds.

| Field | Full BLAS | Shadow BLAS |
| --- | --- | --- |
| Index type | `VK_INDEX_TYPE_NONE_KHR` | `VK_INDEX_TYPE_UINT32` |
| Index address | Zero | Address of blocker triples |
| Primitive count | `N` | `K` |
| Primitive byte offset, first vertex, transform offset | All zero | All zero |

In the tiny scene, the filtered geometry has one primitive but its highest vertex index is 5. Setting `maxVertex` to 2 would describe the wrong vertex range. The count passed to the build is **one triangle**, even though the index buffer contains three integers. See the [Vulkan triangle input fields](https://docs.vulkan.org/refpages/latest/refpages/source/VkAccelerationStructureGeometryTrianglesDataKHR.html).

In Vulkan traversal, **opaque** means hardware may accept the intersection without asking the shader to approve it. A glass surface can have this flag. The closest query needs to hit that surface so the material shader can compute reflection or refraction. The shadow query excludes it through the instance selection.

### Plan each build

Repeat this procedure for each BLAS and finally the TLAS. The TLAS geometry contains instance records and its primitive count is the number of instances.

1. Create a build description with type bottom-level or top-level, mode `BUILD`, one geometry and the desired flags. For a static scene, `PREFER_FAST_TRACE` asks the driver to favor later queries over quick construction.
2. Pass the description and one maximum primitive count per geometry to [`vkGetAccelerationStructureBuildSizesKHR`](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetAccelerationStructureBuildSizesKHR.html) for a device build. Record `accelerationStructureSize` and `buildScratchSize`. The first is persistent storage. The second is temporary working space.
3. Allocate a backing buffer of the requested size. Create the acceleration structure handle with `vkCreateAccelerationStructureKHR` at offset zero in that buffer. Set the handle as the build destination.
4. Keep the geometry description, primitive count and range fields together until you record the build command. Creating the handle reserves the destination. The actual work runs when you submit the recorded commands.

To prepare the TLAS, make one [instance record](https://docs.vulkan.org/refpages/latest/refpages/source/VkAccelerationStructureInstanceKHR.html) per selected BLAS. Give each the mask from part 4. With world-space vertices, use this row-major 3 × 4 transform.

```text
1  0  0  0
0  1  0  0
0  0  1  0
```

Set the custom index and shader binding table record offset to zero. Disable triangle facing culling for this two-sided example. Use the API's instance packing helpers for the 24-bit and 8-bit fields. Store the **BLAS device address** from [`vkGetAccelerationStructureDeviceAddressKHR`](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetAccelerationStructureDeviceAddressKHR.html) in the instance reference. The backing buffer's address can differ. Upload the records as a contiguous array, use a 16-byte-aligned address and set `arrayOfPointers = false`.

### Record the dependencies

One scratch allocation can serve all the builds if they run sequentially. Take the largest requested scratch size `S` and the device's required scratch alignment `A`. Allocate at least `S + A − 1` bytes. Round the actual base **device address** up to the next multiple of `A`, leaving an already aligned address unchanged. Verify at least `S` bytes remain.

```text
upload positions, optional indices and instance records
              │
              ▼
        build full BLAS ──────────────┐
              │                       │
        reuse scratch safely          │
              ▼                       │
        build shadow BLAS if mixed    │
              │                       │
              └──── both ready ───────┘
                         │
                         ▼
                   build TLAS
                         │
              make writes visible
                         ▼
                 compute dispatch
```

Record separate `vkCmdBuildAccelerationStructuresKHR` calls for dependent builds. A single call containing several builds provides no ordering between them. A barrier orders the relevant operations and makes earlier memory writes visible to later readers. On a single queue use the following dependencies. “AS build” denotes the acceleration structure build stage.

| Boundary | Source stage and access | Destination stage and access |
| --- | --- | --- |
| Staging copy to build inputs, if used | Transfer, transfer write | AS build, shader read |
| Sequential builds sharing scratch | AS build, AS read and write | AS build, AS read and write |
| BLAS data consumed by TLAS | AS build, AS write | AS build, AS read |
| TLAS ready for inline queries | AS build, AS write | Compute shader, AS read |

The scratch barrier can also cover the BLAS dependency. Use the corresponding `ACCELERATION_STRUCTURE_BUILD`, `ACCELERATION_STRUCTURE_READ` and `ACCELERATION_STRUCTURE_WRITE` Vulkan flags. The [build command reference](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBuildAccelerationStructuresKHR.html) distinguishes scratch access from ordinary geometry input reads.

Wait for the build fence before releasing temporary inputs and scratch. Keep the shading arrays alive independently. The TLAS references its BLAS objects, so keep those objects and all their backing storage alive while rays can use them. Once the last query has finished, destroy the TLAS before the BLAS objects, and destroy each object before releasing its backing buffer.

### Know what a mixed scene costs

The tiny example needs six packed vertices, or 72 bytes, and three 32-bit indices, or 12 bytes. Those numbers describe temporary geometry inputs. Only the driver's size query tells you how much space the built structures and scratch need. A mixed scene with one pane and a million opaque triangles can require a second BLAS almost as large as the full one.

Rebuild the selection when geometry, triangle order or blocker membership changes. A transmission change from 0.8 to 0.9 leaves membership unchanged. A change from 0.8 to 0.4 moves a triangle into the blocker set. If you reload while rendering, finish any work using the old scene before freeing it. On allocation failure, release partial builds and keep the software path available.

## 6. Compute queries

### Start with a headless test

A useful first GPU program accepts a list of rays and produces one result per ray. Give the shader no camera, light sampling or random state. The CPU already knows exactly what each test ray should return.

Use the following **teaching layout** for a single compute pipeline. The binding numbers are a convenient choice for your own test. The renderer uses different slots because it already has scene and queue descriptors.

| Set 0 binding | Descriptor type | Contents |
| ---: | --- | --- |
| 0 | Acceleration structure | One TLAS |
| 1 | Read-only storage buffer | Input rays |
| 2 | Writable storage buffer | Closest results |
| 3 | Writable storage buffer | One 32-bit occlusion flag per ray |

An input record can occupy 32 bytes. Put `origin.xyz, tMin` in the first four floats, then `direction.xyz, tMax` in the next four. For the output, use 16 bytes per closest result with three floats `t, u, v` and one unsigned 32-bit ID. Reserve `0xffffffff` for a miss. Write every field on every path, including misses. Represent a shadow answer as 0 or 1 so the CPU and shader agree on the storage width.

Create a descriptor set layout with compute visibility. Reserve space in the pool for one acceleration structure descriptor and three storage buffer descriptors. Allocate the set, write the buffer ranges, and attach a [`VkWriteDescriptorSetAccelerationStructureKHR`](https://docs.vulkan.org/refpages/latest/refpages/source/VkWriteDescriptorSetAccelerationStructureKHR.html) containing the TLAS handle to the descriptor write through `pNext`. Both counts are one. The shader declaration must match the set, binding and type.

Create a pipeline layout from that set layout. If you pass the ray count as a 32-bit push constant, declare the matching four-byte compute range. Compile the compute entry point to SPIR-V with ray-query support. Bind the pipeline and set, supply the count and dispatch one thread per ray. With 128 threads per workgroup, launch `ceil(rayCount / 128)` groups and immediately return when the global thread index is outside the input.

### Ask the two questions

The ray query is a small state machine private to one invocation. Initializing it supplies the scene, ray flags, instance mask and ray interval. Advancing it runs traversal until the shader must decide a candidate or traversal ends. The final committed status tells you whether a hit survived.

```text
closest(ray)
    if scene is empty or the interval is empty    return miss
    q = beginQuery(TLAS, ray, mask = 0x01, flags = FORCE_OPAQUE)
    advance q
    if q has no committed triangle                return miss
    return (committed primitive ID, t, u, v)

occluded(ray)
    if scene is empty or the interval is empty    return false
    flags = FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH
    q = beginQuery(TLAS, ray, mask = 0x02, flags = flags)
    advance q
    return q has a committed triangle
```

In Slang, the corresponding operations are `TraceRayInline`, `Proceed`, `CommittedStatus`, `CommittedPrimitiveIndex`, `CommittedRayT` and `CommittedTriangleBarycentrics`. Set the ray description's origin, direction, minimum and maximum explicitly. The first-hit flag belongs only on the shadow query. A traversal engine can reach a farther triangle before the nearer one.

**Why is one advance enough?** Every eligible primitive in this design is an opaque triangle from the query's perspective. The query can finish without returning a candidate to the shader. If you add procedural primitives or triangles that need a per-hit decision, revisit this assumption. The general pattern is to keep calling `Proceed` while it returns a candidate, process that candidate, then inspect the final status.

For comparison, the earlier mixed-scene visibility search used a full scene with non-opaque triangles. It could accept the first confirmed hit, but had to check the material before confirming it.

```text
begin a shadow query against the full non-opaque triangle list
while the query presents a candidate
    i = candidate primitive ID
    if blocks(i)
        confirm the candidate triangle
return whether a triangle was committed
```

The filtered design removes that loop and its dependent material reads. A shadow ray intersects only geometry eligible to end its search.

### Read the answers back

For a direct host-visible result buffer, make compute shader writes visible to host reads, submit, wait for a fence and invalidate the mapped range if its memory is noncoherent. For a device-local result, order compute writes before transfer reads, copy into a host-visible buffer, order transfer writes before host reads, then wait and invalidate as required.

Before dispatch, fill output buffers with a conspicuous marker and synchronize the fill before compute writes. A second implementation that accidentally writes nothing must not inherit the previous implementation's correct answers.

Use the center ray twice. Give the shadow query a limit of 4 and then 8. Keep the closest query's long range in both tests, just as you would for a camera. If you use one input record for both queries, copy the ray and replace the upper limit for the closest search.

| Shadow limit | ID | t | u | v | Occluded |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 2 | 0.5 | 0.25 | 0 |
| 8 | 0 | 2 | 0.5 | 0.25 | 1 |

For a visual check, aim parallel rays from a grid in the xy plane along positive z. Color closest hits by triangle ID in one image. Show blocked pixels as black and visible pixels as white in another. At a limit of 4 the visibility image should be entirely white. At 8 it should have a black triangle. The closest image should show the same glass triangle both times.

## 7. Path tracing

### From one camera pixel to a shadow ray

Once the two-ray test passes, add a camera. Pick its origin, a unit forward vector `F`, an approximate up vector, a vertical field of view and an image size `W × H`. For a right-handed camera take `R = normalize(cross(F, up))` and `U = cross(R, F)`. Choose an up vector that is not parallel to `F`. With pixel coordinates starting at the top left, a pinhole camera can use the following equations.

```text
s = tan(vertical field of view in radians / 2)
x = (2 × (pixelX + 0.5) / W − 1) × (W / H) × s
y = (1 − 2 × (pixelY + 0.5) / H) × s
D = normalize(F + x R + y U)
```

The 0.5 terms aim at the pixel center. Later, replace them with random numbers in [0, 1) to sample within the pixel. Trace from the camera along `D` to the nearest surface. On a miss, use the environment color. On a hit, recover the world position from `O + tD` and fetch the triangle using the full-scene ID.

Use `normalize(cross(B − A, C − A))` for a flat geometric normal. For smooth shading, interpolate the three vertex normals with weights `(1 − u − v, u, v)` and normalize again. The geometric normal tells you which side of the actual surface to offset toward. The shading normal controls the lighting calculation.

To ask whether a point light can illuminate a hit at `P`, construct a **new segment**.

```text
towardLight = lightPosition − P
if the light is too close for a stable segment    skip this light sample
side = +1 if dot(geometricNormal, towardLight) >= 0, otherwise −1
origin = P + side × epsilon × geometricNormal
toLight = lightPosition − origin
distance = length(toLight)
if distance <= epsilon + tMin                   skip this light sample
direction = toLight / distance
shadow = ray(origin, direction, tMin, distance − epsilon)
```

The offset moves the start away from the triangle that produced the hit. Recomputing the direction after the offset keeps the segment aimed at the light. Shortening the far end avoids treating a sampled emitter as its own blocker. A tiny offset can leave dark self-intersection speckles. A large one can jump through thin walls and leak light. Choose a value appropriate to your scene scale and test both problems. The teaching formula uses a point light. For a directional light, use its unit direction and a long upper bound.

A first lighting test needs only a diffuse surface with reflectance `albedo` and a point light whose intensity is `I`. Use a normal facing the lit side. If the shadow ray is blocked, the direct contribution is zero. Otherwise use the componentwise RGB expression below.

```text
direct = (albedo / π) × I × max(0, dot(shadingNormal, direction)) / distance²
```

For a white surface, normal incidence, intensity `16π` in each channel and distance 4, the unblocked answer is 1 per channel. Put a blocker between surface and light and the direct term becomes zero. Other lights and indirect illumination can still contribute.

### Add bounces without changing the query contracts

A path carries an accumulated color and a throughput. Throughput describes how much a future light contribution will count after the scattering events already sampled. Initialize it to white. The following simplified loop uses a point light and diffuse scattering.

```text
radiance = black
throughput = white
ray = camera ray
repeat up to the bounce limit
    h = closest(ray)
    if h is a miss
        radiance += throughput × environment(ray.direction)
        stop

    reconstruct the surface using h
    radiance += throughput × emitted light
    build a valid shadow segment toward the point light
    if the segment is valid and clear
        radiance += throughput × direct lighting

    sample the next direction on the diffuse hemisphere
    throughput *= albedo
    ray = offset continuation ray along that direction
```

The simple throughput update assumes cosine-weighted diffuse sampling. To generate that direction from independent uniform values `a, b` in [0, 1), set `r = sqrt(a)`, `φ = 2πb` and form `(r cos φ, r sin φ, sqrt(1 − a))` in a local frame whose z axis is the surface normal. Build the other two axes with cross products against a nonparallel helper vector. The sampling density `cos θ / π` cancels the diffuse cosine and `1 / π`. Other materials generally need the scattering value, cosine and sampling density explicitly.

For the glass example, you can first display glass as a distinct flat color on closest hits. A real glass material needs a separate reflection and transmission model. Its shadow classification alone will never bend a continuation ray. Keep the ray types separate throughout the loop.

### Choose how to schedule the work

A **megakernel** assigns an entire path to a compute invocation. Local variables carry the path state through the loop. This is the simplest way to get an image. It can leave some lanes idle while others keep bouncing.

A **wavefront** renderer stores path state in buffers and runs each stage as a separate dispatch. A queue holds the pixel IDs of paths that still have work. Each bounce consumes one queue and fills another.

```text
camera rays → active queue → closest intersections → shading
                                 ▲                     │
                                 │         ┌───────────┴───────────┐
                                 │         ▼                       ▼
                                 └── next-ray queue          shadow queue
                                                                   │
                                                           visibility test
                                                                   │
                                                        add if unblocked
```

In a first wavefront implementation, assign one stable slot to each pixel. Save the surface's proposed direct contribution with its shadow ray and slot. The shadow pass adds that contribution only if the segment is clear. Save a continuation ray in the next queue only if the path continues. Reset output counts before reuse, synchronize one pass's writes with the next pass's reads and swap queues after each bounce. One shadow ray per slot per bounce allows a single writer in the shadow pass. Multiple light samples require a reduction or another way to prevent competing writes.

Both schedules can call the same two queries. The wavefront renderer in this project already supported hardware traversal. The added hardware megakernel reuses its TLAS. The software megakernel stays available for comparisons and devices without the required features.

## 8. Validation

### Tests with known answers

Use the scene from part 1. Restore the original two materials, center ray and long closest range before each independent test. Rebuild the geometry selection after material changes.

| Change | Expected observation | What it tests |
| --- | --- | --- |
| Light at 4, then at 8 | Clear, then blocked. Closest stays glass. | Segment length and query masks |
| Start at `(0, 0, 3)`, aim along positive z | Wall, ID 1 at `t = 3` | Correct full-scene primitive numbering |
| Start at `(0, 0, 8)`, aim along negative z | Wall, ID 1 at `t = 2` | Negative directions and two-sided hits |
| Start at `(2, 0, 0)` | Miss and clear | Parallel ray outside a slab |
| Start at `(0.75, 0.75, 0)` | Boxes hit, triangles missed | Box overlap alone is insufficient |
| Put the glass at `spec_trans = 0.5` | Near light blocked, one full instance with mask 3 | Inclusive threshold |
| Set the glass to `0.5001` | Near light clear, two instances | Correct side of the threshold |
| Make both triangles glass | Long shadow clear, camera still hits triangle 0 | No eligible shadow instance |
| Remove both triangles | Miss and clear, no traversal | Empty-scene handling |

**GPU check.** On the RTX 3080 Ti, the software traversal and hardware queries both passed 24 nonempty cases. The check combined the first six ray setups above (counting the two light distances separately) with four pairs of transmission values for the pane and wall. Those pairs were `(0.85, 0)`, `(0.5, 0)`, `(0.5001, 0)` and `(0.85, 0.85)`. The empty-scene case is a host-side check and was outside this GPU run.

For randomized testing, save the rays once and give exactly the same input bytes to all implementations. Compare the hit/miss decision first. For ordinary interior hits on unique triangles, compare IDs, distance and barycentrics. For a first floating-point check, try `abs(a − b) <= 1e-5 × max(1, abs(a), abs(b))` and inspect failures. Also compare reconstructed hit positions. A shared edge or a duplicate primitive can produce two plausible IDs at the same point. An occlusion mismatch needs separate inspection because it changes whether light reaches a surface.

### Try a new scene without the recipe

Keep the same triangle shape. Store four triangles in the following order. Leave the ray at the origin pointing along positive z.

| Scene ID | Depth | Transmission |
| ---: | ---: | ---: |
| 0 | 9 | 0.00 |
| 1 | 2 | 0.80 |
| 2 | 5 | 0.50 |
| 3 | 7 | 0.90 |

Before reading the answer, write down the two instance masks, the shadow index buffer, the closest scene ID, and the visibility of lights at depths 4 and 8. Then change triangle 2's transmission to 0.51 and repeat. This deliberately puts the farthest surface first in memory.

<details>
<summary>Check your reasoning</summary>

Both versions have a full instance with mask 1 and a filtered instance with mask 2. The camera hits triangle 1 at distance 2 in both versions.

Initially the blockers are IDs 0 and 2, giving index triples `[0, 1, 2]` and `[6, 7, 8]`. The light at 4 is visible. Triangle 2 blocks the light at 8. Although triangle 0 appears first in storage, it is too far away to block either segment.

After the change only triangle 0 remains in the filtered BLAS. Both lights are visible. The instance masks stayed the same even though the geometry behind one mask changed. Updating only the masks would have left the old blocker at 5.

</details>

### Diagnose the first wrong result

| Symptom | Inspect first |
| --- | --- |
| The silhouette is right but materials move around | Check the order of the shading array against the full BLAS. Check that the closest mask excludes the subset. |
| Glass always casts a solid shadow | Inspect the shadow mask and both instance masks. Check which triangle IDs entered the blocker list. |
| A wall behind the light casts a shadow | Check direction length, `tMax` and the offset origin. |
| All flat triangles disappear | Check the box interval equality case and parallel directions. |
| The picture flickers after scene reload | Check buffer lifetimes, scratch reuse barriers, stale descriptors and the fence protecting the old scene. |
| The first vertices look right and later ones explode | Inspect the byte stride, index type, maximum vertex and whether the build count is in triangles. |
| Every ray reports exactly the previous run's answer | Fill the result buffer with a marker, verify dispatch dimensions and check the readback dependency. |

### Connect the design to this renderer

These are the project's choices if you want your implementation to interoperate with it. The worked example above is independent of these files.

| Responsibility | Project convention |
| --- | --- |
| [Scene ordering](src/scene/mod.rs) | The spatial builder produces the final triangle list. Spatial splits can duplicate references. |
| [Software traversal](src/shaders/pt/modules/bvh.slang) | 32-byte binary nodes, one postponed sibling per level, depth cap 64 |
| [Shader records](src/shaders/pt/modules/layouts.slang) | Scene set 0 has nodes at binding 1, materials at 2 and triangles at 3. Materials use 112 bytes with transmission at byte 68. Triangles use 144 bytes with material ID at byte 0 and positions at bytes 16, 32 and 48. |
| [Vulkan builder](src/vulkan/path_tracer/accel.rs) | One packed position upload, optional blocker indices, one TLAS and shared build scratch |
| [Inline queries](src/shaders/pt/modules/trace_hw.slang) | TLAS at set 1, binding 19. Slang writes the binding first in `vk::binding(19, 1)`. |
| [Megakernel](src/shaders/pt/kernels/mega.slang) | The `PT_HW_RQ` variant uses both hardware queries. The software variant uses only set 0. |
| [Wavefront scheduling](src/vulkan/path_tracer/wavefront.rs) | Intersection, shadow and ReSTIR visibility passes share the hardware scene. The hardware megakernel reuses this pipeline layout. |
| [Mode selection](src/vulkan/path_tracer/mod.rs) | Use software traversal when disabled, unsupported, missing a usable variant, or out of device memory during acceleration structure construction. |

Keep the software and hardware shader modules separate so the software path does not require ray-query capabilities. When swapping shaders, verify that the descriptor types, sets and binding numbers match the layout before replacing a working pipeline.

## 9. Performance

### Measure one change at a time

Use three separate comparisons. To evaluate a software tree, keep the triangle test and ray set fixed and change only the tree. To evaluate the blocker filter, compare the previous hardware candidate loop against the new hardware query. To evaluate the megakernel, keep shading fixed and switch the traversal backend.

1. Prepare the scene and ray buffers outside the timed region. Verify results before timing. Use the same ray ordering for both versions.
2. Place GPU timestamps before and after the dispatch on the same queue. Use a queue that supports timestamps and multiply the tick difference by the device's timestamp period to get nanoseconds. CPU submission time measures different work.
3. Warm up both pipelines, alternate their order and use the median of repeated samples. Compute speedup as previous time divided by new time. For a batch taking milliseconds, millions of rays per second equals `rayCount / (1000 × milliseconds)`.
4. Record build time and peak memory separately. If the extra build takes 10 ms and saves 0.2 ms per frame, it takes 50 frames to recover that cost. These are illustrative numbers. The timings below cover dispatches only.

The following measurements used an NVIDIA GeForce RTX 3080 Ti. Both shadow ray sets exceeded 10× with 16 and 32 glass panes. The complete megakernel remained below 10× on both measured scenes.

### Shadow queries on the same hardware

The stress scene placed seven opaque boxes behind staggered glass panes. Rays stopped at a finite light plane. Camera-aligned rays shared an origin. Incoherent rays varied both origin and direction.

| Panes | Camera-aligned speedup | Incoherent, previous | Incoherent, filtered | Incoherent speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.75× | 0.0773 ms | 0.0372 ms | 2.08× |
| 4 | 3.94× | 0.1789 ms | 0.0373 ms | 4.80× |
| 8 | 6.77× | 0.3115 ms | 0.0372 ms | 8.37× |
| 16 | 12.83× | 0.5858 ms | 0.0372 ms | 15.75× |
| 32 | 24.77× | 1.1371 ms | 0.0373 ms | 30.48× |

Adding panes left the blocker geometry unchanged. That explains why the filtered query stayed near 0.037 ms while the old query took longer with each additional layer.

For the mixed mesh tests, the benchmark assigned glass to every third source triangle. Camera-aligned rays tested visibility from a fixed viewpoint. Incoherent rays aimed at triangle centers from randomized origins, with shadow distances alternating between 95% and 105% of the distance to the target. The following results use the renderer’s spatial BVH builder.

| Mixed scene | Camera-aligned shadow speedup | Incoherent shadow speedup |
| --- | ---: | ---: |
| Sponza | 5.67× | 3.18× |
| Dragon | 1.43× | 1.31× |

Both hardware versions marked fully opaque scenes as opaque during the build. Their shadow timings and the hardware closest-hit timings stayed near baseline. The extra BLAS offers the most benefit when many rays would otherwise encounter several transmissive surfaces.

### Complete megakernel dispatch

This headless test rendered 1024 × 512 pixels at one sample per pixel with an eight-bounce limit, a default flat-shaded material, one point light and a black environment. Timings include shading and accumulation. They exclude scene setup, the GUI and presentation.

| Scene | Software BVH | Hardware ray queries | Speedup |
| --- | ---: | ---: | ---: |
| Sponza | 10.22387 ms | 1.29402 ms | 7.90× |
| Dragon | 1.77187 ms | 0.21152 ms | 8.38× |

The rest of a frame still takes time. For example, if shadows take 2 ms of a 10 ms frame, a 30× improvement in shadows alone brings the frame to roughly 8.07 ms. That is a 1.24× overall speedup.

### Validation and raw data

Each timing is the median of 21 interleaved GPU timestamp measurements after five warmups. Traversal batches contained 524,288 rays. Uploads, structure builds and readbacks were outside the timed interval.

The [traversal measurements](benches/results/gpu_bvh_rtx_3080_ti.csv) cover 42 batches. **All 22,020,096 results matched bit for bit between the previous and new hardware implementations.**

- The `ast32` and `spatial` rows use the same rays with different triangle orderings and duplication. Vulkan builds its own acceleration structures over each triangle list.
- Rows ending in `_shadow` and all `glass-*` rows measure visibility. The remaining rows measure closest hits.
- `hw_speedup` compares the previous and new hardware queries. `sw_to_hw_speedup` compares software traversal with the new hardware query. The benchmark rounds times and ratios independently.

Software and hardware use different triangle intersection algorithms and can disagree near edges. They returned different visibility results for 714 of 8,388,608 mesh shadow queries. For closest hits, spatial splits can also give the same triangle multiple indices. Both megakernel variants wrote finite output at every pixel. Absolute red-channel differences exceeded 0.001 at 599 pixels on Sponza and 19 on Dragon.

### Check a scene in the renderer

1. Choose **Path tracer (wavefront)** or **Path tracer (mega)**. Keep the camera, resolution, bounce limit and sampler fixed.
2. Toggle **HW ray query** within that mode. The control appears when a usable hardware pipeline is available. Switching traversal resets accumulation.
3. In wavefront mode, open **Wavefront breakdown** and compare **Intersect** and **Shadow** separately, then check **Total**. For a pixel-level comparison in either mode, enable **Freeze frame counter** so both runs draw the same samples.

The checkbox compares software and hardware traversal. Repeating the historical hardware comparison requires the previous shader and acceleration builder. The original benchmark workspace used `target/ast32-cpu/measure.cmd` with prebuilt shaders and binaries. Those local artifacts are absent from a clean checkout. The CSV preserves the measured values.
