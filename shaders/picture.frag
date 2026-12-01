#version 450

// Анаглифное сэмплирование «картины»: изображение сэмплируется несколько
// раз с разными текстурными координатами — «левый» и «правый» глаз видят
// картинку со сдвигом, каналы модулируются (красный из одного сэмпла,
// сине-зелёные из другого). Смещение глаз и фаза колебаний зависят от
// времени, поэтому эффект не статичен. Включение эффекта и его параметры
// передаются push-константами, а не данными модели в uniform-буфере.

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 lightSpacePosition;

// Точечный источник: xyz — позиция, w — радиус действия;
// rgb — цвет, w — интенсивность.
struct PointLight {
	vec4 positionRange;
	vec4 colorIntensity;
};

// Прожекторный источник: дополнительно хранит направление,
// косинусы внешнего и внутреннего углов для мягкого края конуса.
struct SpotLight {
	vec4 positionRange;
	vec4 directionCosOuter;
	vec4 colorIntensity;
	vec4 innerCos;
};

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

layout(set = 0, binding = 1) readonly buffer PointLightBlock {
	PointLight lights[];
} pointLights;

layout(set = 0, binding = 2) readonly buffer SpotLightBlock {
	SpotLight lights[];
} spotLights;

layout(set = 1, binding = 0) uniform ModelBlock {
	mat4 model;
	mat4 normalMatrix;
	vec4 albedo;
	vec4 specular;
} modelBlock;

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;

// Карта теней: изображение глубины с точки зрения солнца и сэмплер
// сравнения (compareOp = «меньше»).
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

// Push-константы эффекта:
// x — включён ли анаглиф (0 — обычное сэмплирование, 1 — анаглиф);
// y — время в секундах для анимации;
// z — сила эффекта: базовое смещение текстурных координат между глазами;
// w — амплитуда колебания смещения от времени.
layout(push_constant) uniform EffectBlock {
	vec4 anaglyph;
} effect;

layout(location = 0) out vec4 outColor;

// Затухание по закону обратных квадратов с мягким срезом у границы радиуса.
float attenuation(float distanceToLight, float range) {
	const float distanceSquared = max(distanceToLight * distanceToLight, 1e-4);
	const float ratio = clamp(distanceToLight / max(range, 1e-3), 0.0, 1.0);
	const float cutoff = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);

	return cutoff / distanceSquared;
}

// Модель Блинна-Фонга: рассеянная часть + блик.
vec3 blinnPhong(vec3 normal, vec3 viewDir, vec3 lightDir, vec3 lightColor,
                vec3 albedo, vec3 specularColor, float shininess) {
	const float nDotL = max(dot(normal, lightDir), 0.0);

	if (nDotL <= 0.0) {
		return vec3(0.0);
	}

	const vec3 halfVector = normalize(lightDir + viewDir);
	const float nDotH = max(dot(normal, halfVector), 0.0);
	const float specular = pow(nDotH, max(shininess, 1.0)) * nDotL;

	return lightColor * (albedo * nDotL + specularColor * specular);
}

// Альбедо картины: обычный сэмпл или анаглифная смесь двух сэмплов.
vec3 sampleAlbedo() {
	// Обычное сэмплирование: один сэмпл по исходным координатам.
	if (effect.anaglyph.x < 0.5) {
		return texture(albedoTexture, inUV).rgb * modelBlock.albedo.rgb;
	}

	// Смещение между глазами пульсирует от времени: картинка «дышит»,
	// глубина стереоэффекта периодически нарастает и спадает.
	const float offset = effect.anaglyph.z *
	                     (1.0 + effect.anaglyph.w * sin(effect.anaglyph.y * 2.0));

	// Левый глаз: сэмпл со сдвигом влево, берётся только красный канал.
	// Правый глаз: сэмпл со сдвигом вправо, берутся зелёный и синий каналы.
	const vec3 leftSample = texture(albedoTexture, inUV + vec2(-offset, 0.0)).rgb;
	const vec3 rightSample = texture(albedoTexture, inUV + vec2(offset, 0.0)).rgb;

	// Модуляция цвета: каналы сэмплов умножаются на маски анаглифных очков.
	const vec3 color = leftSample * vec3(1.0, 0.0, 0.0) +
	                   rightSample * vec3(0.0, 1.0, 1.0);

	return color * modelBlock.albedo.rgb;
}

// Коэффициент затенения от направленного источника: 0 — в тени, 1 — освещён.
float shadowFactor(vec3 normal, vec3 lightDir) {
	if (sceneBlock.shadowParams.w < 0.5) {
		return 1.0;
	}

	const vec3 projected = lightSpacePosition.xyz / lightSpacePosition.w;

	// Из NDC [-1, 1] в текстурные координаты [0, 1]. Ось Y в Vulkan
	// направлена вниз, поэтому её знак меняется.
	const vec2 uv = vec2(projected.x * 0.5 + 0.5, projected.y * 0.5 + 0.5);

	if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || projected.z > 1.0) {
		return 1.0;
	}

	const float nDotL = max(dot(normal, lightDir), 0.0);
	if (nDotL <= 0.0) {
		return 1.0;
	}

	const float depth = projected.z - sceneBlock.shadowParams.y;
	const float texel = sceneBlock.shadowParams.x;

	float sum = 0.0;

	for (int y = -1; y <= 1; ++y) {
		for (int x = -1; x <= 1; ++x) {
			const vec2 offset = vec2(float(x), float(y)) * texel;
			sum += texture(shadowMap, vec3(uv + offset, depth));
		}
	}

	return sum / 9.0;
}

void main() {
	const vec3 normal = normalize(worldNormal);
	const vec3 viewDir = normalize(sceneBlock.cameraPosition.xyz - worldPosition);
	const vec3 albedo = sampleAlbedo();
	const vec3 specularColor = modelBlock.specular.rgb;
	const float shininess = modelBlock.specular.a;

	// Рассеянный (ambient) свет.
	vec3 color = sceneBlock.ambientColor.rgb * sceneBlock.ambientColor.a * albedo;

	// Направленный источник: затухания нет, направление задано сценой.
	{
		// directionalDirection задан к источнику, то есть это и есть
		// направление от поверхности к солнцу.
		const vec3 lightDir = normalize(sceneBlock.directionalDirection.xyz);
		const vec3 lightColor = sceneBlock.directionalColor.rgb * sceneBlock.directionalDirection.w;

		const float shadow = shadowFactor(normal, lightDir);

		color += blinnPhong(normal, viewDir, lightDir, lightColor, albedo,
		                    specularColor * sceneBlock.directionalColor.a, shininess) * shadow;
	}

	// Точечные источники: затухание по закону обратных квадратов.
	const int pointLightCount = int(sceneBlock.lightCounts.x);

	for (int i = 0; i < pointLightCount; ++i) {
		const PointLight light = pointLights.lights[i];
		const vec3 toLight = light.positionRange.xyz - worldPosition;
		const float distanceToLight = length(toLight);

		if (distanceToLight > light.positionRange.w) {
			continue;
		}

		const vec3 lightDir = toLight / max(distanceToLight, 1e-4);
		const vec3 lightColor = light.colorIntensity.rgb * light.colorIntensity.w
		                     * attenuation(distanceToLight, light.positionRange.w);

		color += blinnPhong(normal, viewDir, lightDir, lightColor, albedo,
		                    specularColor, shininess);
	}

	// Прожекторные источники: конус с мягкими краями и затуханием.
	const int spotLightCount = int(sceneBlock.lightCounts.y);

	for (int i = 0; i < spotLightCount; ++i) {
		const SpotLight light = spotLights.lights[i];
		const vec3 toLight = light.positionRange.xyz - worldPosition;
		const float distanceToLight = length(toLight);

		if (distanceToLight > light.positionRange.w) {
			continue;
		}

		const vec3 lightDir = toLight / max(distanceToLight, 1e-4);
		const vec3 direction = normalize(light.directionCosOuter.xyz);
		const float cosAngle = dot(-lightDir, direction);

		const float cosInner = max(light.innerCos.x, light.directionCosOuter.w + 1e-4);
		const float spot = smoothstep(light.directionCosOuter.w, cosInner, cosAngle);

		if (spot <= 0.0) {
			continue;
		}

		const vec3 lightColor = light.colorIntensity.rgb * light.colorIntensity.w
		                     * attenuation(distanceToLight, light.positionRange.w) * spot;

		color += blinnPhong(normal, viewDir, lightDir, lightColor, albedo,
		                    specularColor, shininess);
	}

	outColor = vec4(color, 1.0);
}
