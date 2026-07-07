// Thin-film iridescence (BIGPLAN §3.10): Belcour & Barla 2017, "A Practical
// Extension to Microfacet Theory for the Modeling of Varying Iridescence".
// Airy summation of the two-interface reflections evaluated against Gaussian
// fits of the CIE sensitivity functions — closed-form RGB, no spectral
// rendering.
//
// Provenance: ported from the Khronos glTF-Sample-Renderer implementation of
// KHR_materials_iridescence (source/Renderer/shaders/iridescence.glsl,
// Apache-2.0), which is the reference port of the paper's supplemental. The
// substrate-F0 -> complex-IOR inversion n = (1+sqrt(F0))/(1-sqrt(F0)) is the
// one the plan calls for.
//
// The result replaces the Fresnel factor of the specular/metal microfacet
// lobes: F_effective = lerp(F_normal, F_airy, thin_film_weight). Film is
// smooth — it enters only through Fresnel at the half vector.
import sampling;

float tf_sq(float x) { return x * x; }
float3 tf_sq3(float3 x) { return x * x; }

float3 tf_schlick(float3 f0, float mu) {
    return f0 + (1.0 - f0) * pow(1.0 - mu, 5.0);
}

// F0 -> IOR (air interface assumed on top; F0 == 1 not handled)
float3 tf_fresnel0_to_ior(float3 f0) {
    float3 sqrt_f0 = sqrt(clamp(f0, 0.0, 0.9999));
    return (1.0 + sqrt_f0) / (1.0 - sqrt_f0);
}

float3 tf_ior_to_fresnel0(float3 transmitted_ior, float incident_ior) {
    return tf_sq3((transmitted_ior - incident_ior) / (transmitted_ior + incident_ior));
}

float tf_ior_to_fresnel0_s(float transmitted_ior, float incident_ior) {
    return tf_sq((transmitted_ior - incident_ior) / (transmitted_ior + incident_ior));
}

// CIE sensitivity under Gaussian fits, evaluated at optical path difference
// OPD (nanometers) and phase shift.
float3 tf_eval_sensitivity(float opd, float3 shift) {
    float phase = 2.0 * PI * opd * 1.0e-9;
    const float3 val = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    const float3 pos = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    const float3 var = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);

    float3 xyz = val * sqrt(2.0 * PI * var) * cos(pos * phase + shift)
               * exp(-phase * phase * var);
    xyz.x += 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09)
           * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
    xyz /= 1.0685e-7;

    // XYZ -> Rec.709 (rows of the standard matrix)
    return float3(dot(float3(3.2404542, -1.5371385, -0.4985314), xyz),
                  dot(float3(-0.9692660, 1.8760108, 0.0415560), xyz),
                  dot(float3(0.0556434, -0.2040259, 1.0572252), xyz));
}

// Airy-summation iridescent Fresnel. cos_theta1 is measured in the outside
// medium; thickness in nanometers; base_f0 is the substrate's Schlick F0
// (scalar dielectric or conductor RGB).
float3 tf_eval_iridescence(float outside_ior, float film_ior, float cos_theta1,
                           float thickness_nm, float3 base_f0) {
    // ultra-thin films smoothly collapse to the plain interface
    float iridescence_ior = lerp(outside_ior, film_ior,
                                 smoothstep(0.0, 0.03, thickness_nm * 1e-3));
    float sin_theta2_sq = tf_sq(outside_ior / iridescence_ior) * (1.0 - tf_sq(cos_theta1));
    float cos_theta2_sq = 1.0 - sin_theta2_sq;
    if (cos_theta2_sq < 0.0)
        return float3(1, 1, 1); // TIR at the film entry
    float cos_theta2 = sqrt(cos_theta2_sq);

    // first interface (outside -> film)
    float r0 = tf_ior_to_fresnel0_s(iridescence_ior, outside_ior);
    float r12 = r0 + (1.0 - r0) * pow(1.0 - cos_theta1, 5.0);
    float t121 = 1.0 - r12;
    float phi12 = iridescence_ior < outside_ior ? PI : 0.0;
    float phi21 = PI - phi12;

    // second interface (film -> substrate)
    float3 base_ior = tf_fresnel0_to_ior(base_f0);
    float3 r1 = tf_ior_to_fresnel0(base_ior, iridescence_ior);
    float3 r23 = tf_schlick(r1, cos_theta2);
    float3 phi23 = float3(base_ior.x < iridescence_ior ? PI : 0.0,
                          base_ior.y < iridescence_ior ? PI : 0.0,
                          base_ior.z < iridescence_ior ? PI : 0.0);

    float opd = 2.0 * iridescence_ior * thickness_nm * cos_theta2;
    float3 phi = phi21 + phi23;

    float3 r123 = clamp(r12 * r23, 1e-5, 0.9999);
    float3 r123_sqrt = sqrt(r123);
    float3 rs = tf_sq(t121) * r23 / (1.0 - r123);

    // C0 term + two harmonics of the Airy series
    float3 intensity = r12 + rs;
    float3 cm = rs - t121;
    for (int m = 1; m <= 2; m++) {
        cm *= r123_sqrt;
        float3 sm = 2.0 * tf_eval_sensitivity(float(m) * opd, float(m) * phi);
        intensity += cm * sm;
    }

    return max(intensity, 0.0);
}
