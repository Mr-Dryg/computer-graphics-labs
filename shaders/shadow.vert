#version 450

// Вершинный шейдер прохода карты теней: геометрия проецируется матрицей
// ортографической проекции солнца. Фрагментного шейдера нет — пишется
// только глубина.

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(set = 0, binding = 0) uniform SceneBlock {
	mat4 viewProjection;
	vec4 cameraPosition;
	vec4 ambientColor;
	vec4 directionalDirection;
	vec4 directionalColor;
	vec4 lightCounts;
	// Матрица вида-проекции солнца: вид из LookAt, проекция ортографическая.
	mat4 lightViewProjection;
	// x — размер текселя карты теней, y — сдвиг глубины в шейдере.
	vec4 shadowParams;
} sceneBlock;

layout(set = 1, binding = 0) uniform ModelBlock {
	mat4 model;
	mat4 normalMatrix;
	vec4 albedo;
	vec4 specular;
} modelBlock;

void main() {
	gl_Position = sceneBlock.lightViewProjection * modelBlock.model * vec4(inPosition, 1.0);
}
