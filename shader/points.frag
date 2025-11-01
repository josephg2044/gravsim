#version 410 core

uniform bool uIsLine;

in vec3 vColor;
out vec4 fragColor;

void main() {
    if (uIsLine) {
        fragColor = vec4(vColor, 1.0);
        return;
    }

    vec2 coord = gl_PointCoord - vec2(0.5);
    float dist = length(coord);
    if (dist > 0.5) {
        discard;
    }
    float alpha = smoothstep(0.5, 0.0, dist);
    fragColor = vec4(vColor, alpha);
}
