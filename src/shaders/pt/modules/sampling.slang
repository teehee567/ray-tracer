// Shared constants and low-level sampling helpers.

static const float PI = 3.14159265358979323;
static const float INV_PI = 0.31830988618379067;
static const float TWO_PI = 6.28318530717958648;

// Rec. 709 luminance — must match the CPU-side power-CDF build.
float luminance(float3 c) {
    return 0.212671 * c.x + 0.715160 * c.y + 0.072169 * c.z;
}

float power_heuristic(float a, float b) {
    float t = a * a;
    return t / (t + b * b);
}

// Orthonormal basis around n (n = local z).
void onb(float3 n, out float3 t, out float3 b) {
    float3 up = abs(n.z) < 0.999 ? float3(0, 0, 1) : float3(1, 0, 0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

float3 to_world(float3 t, float3 b, float3 n, float3 v) {
    return v.x * t + v.y * b + v.z * n;
}

// Cosine-weighted hemisphere around local z; pdf = z / π.
float3 sample_cosine_hemisphere(float r1, float r2) {
    float r = sqrt(r1);
    float phi = TWO_PI * r2;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - r1)));
}

// Concentric disc (Shirley–Chiu), radius 1.
float2 sample_disc(float r1, float r2) {
    float2 u = 2.0 * float2(r1, r2) - 1.0;
    if (u.x == 0.0 && u.y == 0.0)
        return float2(0, 0);
    float r, theta;
    if (abs(u.x) > abs(u.y)) {
        r = u.x;
        theta = (PI / 4.0) * (u.y / u.x);
    } else {
        r = u.y;
        theta = (PI / 2.0) - (PI / 4.0) * (u.x / u.y);
    }
    return r * float2(cos(theta), sin(theta));
}

// Uniform barycentric weights for a triangle's three vertices.
float3 sample_triangle_bary(float r1, float r2) {
    float sq = sqrt(r1);
    float a = 1.0 - sq;
    float b = r2 * sq;
    return float3(a, b, 1.0 - a - b);
}
