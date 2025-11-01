#version 410 core

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aRadius;

uniform mat4 uViewProj;
uniform float uPointScale;

out vec3 vColor;

void main() {
    vec4 clip = uViewProj * vec4(aPosition, 1.0);
    gl_Position = clip;
    float size = max(1.5, (aRadius * uPointScale) / max(clip.w, 0.001));
    gl_PointSize = size;
    vColor = aColor;
}
