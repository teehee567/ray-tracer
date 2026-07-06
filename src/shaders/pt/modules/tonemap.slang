// Firefly clamp + filmic tonemap — exact parity constants from main.comp.
import sampling;

float3 suppress_fireflies(float3 color, float max_value) {
    float lum = luminance(color);
    if (lum > max_value)
        color *= max_value / lum;
    return color;
}

float3 filmic_tone_mapping(float3 color) {
    color *= 1.5; // pre-exposure

    const float A = 0.15;
    const float B = 0.50;
    const float C = 0.10;
    const float D = 0.20;
    const float E = 0.02;
    const float F = 0.30;

    float3 result = ((color * (A * color + C * B) + D * E) / (color * (A * color + B) + D * F)) - E / F;

    const float white = 11.2;
    result /= ((white * (A * white + C * B) + D * E) / (white * (A * white + B) + D * F)) - E / F;

    const float saturation = 1.7;
    float3 lum = float3(dot(result, float3(0.2126, 0.7152, 0.0722)));
    result = lerp(lum, result, saturation);

    return pow(max(result, 0.0), float3(1.0 / 2.4));
}
