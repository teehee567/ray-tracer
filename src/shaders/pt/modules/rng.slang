// PCG hashing + the per-pixel random stream.

uint pcg_hash(uint x) {
    uint state = x * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Decorrelated per-pixel, per-frame seed (BIGPLAN §2.7). Replaces the old
// weak seed x + res.x*y + frame*x*y, whose frame term vanished on row/col 0.
uint seed_rng(uint pixel_index, uint frame) {
    return pcg_hash(pcg_hash(pixel_index) ^ pcg_hash(frame * 0x9E3779B9u));
}

// Draw in [0, 1). Same PCG step as the GLSL pgc_random, but divided by 2^32
// so it can never return exactly 1.0.
float rand(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return float(word) / 4294967296.0;
}
