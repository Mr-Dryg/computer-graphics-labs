#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

// Набор дескрипторов 0 — общие данные сцены.
layout(set = 0, binding = 0) uniform SceneBlock {
	mat4 viewProjection;
	vec4 cameraPosition;
	vec4 ambientColor;
	vec4 directionalDirection;
	vec4 directionalColor;
	// x — число точечных источников, y — число прожекторных.
	vec4 lightCounts;
	// Матрица вида-проекции солнца: вид из LookAt, проекция ортографическая.
	mat4 lightViewProjection;
	// x — размер текселя карты теней, y — сдвиг глубины в шейдере.
	vec4 shadowParams;
} sceneBlock;

// Набор дескрипторов 1 — данные конкретной модели.
layout(set = 1, binding = 0) uniform ModelBlock {
	mat4 model;
	mat4 normalMatrix;
	vec4 albedo;
	vec4 specular;
} modelBlock;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec2 outUV;
// Позиция во фрагменте в пространстве источника света: по ней берётся
// значение из карты теней.
layout(location = 3) out vec4 lightSpacePosition;

void main() {
	vec4 worldPos = modelBlock.model * vec4(inPosition, 1.0);

	worldPosition = worldPos.xyz;
	worldNormal = normalize((modelBlock.normalMatrix * vec4(inNormal, 0.0)).xyz);
	outUV = inUV;
	lightSpacePosition = sceneBlock.lightViewProjection * worldPos;

	gl_Position = sceneBlock.viewProjection * worldPos;
}
