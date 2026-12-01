#include "application.hpp"

#include "vulkan/vulkan_core.h"

#include <imgui.h>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif
#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace {

auto& context = graphics::internal::context;

// Типы сцены объявлены в namespace application, но используются общим кодом
// файла, поэтому импортируем их в анонимное пространство имён.
using application::Camera;
using application::Material;
using application::PointLight;
using application::SpotLight;

// ---------------------------------------------------------------------------
// Базовые типы
// ---------------------------------------------------------------------------

// Вершина: позиция, процедурно вычисленная нормаль грани и текстурные
// координаты.
struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

// Буфер, к памяти которого CPU имеет прямой доступ.
struct HostBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation{};
	void* mapped = nullptr;
	VkDeviceSize capacity = 0;
};

// Буфер в VRAM: заполняется копированием из staging-буфера командами GPU.
struct DeviceBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation{};
	VkDeviceSize capacity = 0;
};

// Текстура: изображение в VRAM, представление и сэмплер. Изображение
// загружается из файла, копируется через staging-буфер и получает
// цепочку мипмапов.
struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation{};
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
	uint32_t mipLevels = 1;
};

// Материал с текстурой: набор дескрипторов модели, в который привязан
// динамический uniform-буфер свойств и кортеж изображение-сэмплер.
struct TexturedMaterial {
	VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
	std::string name;
};

// Геометрия объекта: вершины хранятся в VRAM, отрисовка идёт без индексов.
struct Mesh {
	DeviceBuffer buffer;
	uint32_t vertexCount = 0;
};

// Данные сцены (набор дескрипторов 0, binding 0). Раскладка совпадает
// со структурой SceneBlock в шейдерах.
struct GpuSceneBlock {
	glm::mat4 viewProjection;
	glm::vec4 cameraPosition;
	glm::vec4 ambientColor;
	glm::vec4 directionalDirection;
	glm::vec4 directionalColor;
	glm::vec4 lightCounts;
	// Матрица вида-проекции солнца: вид из LookAt, проекция ортографическая.
	glm::mat4 lightViewProjection;
	// x — размер текселя карты теней, y — сдвиг глубины в шейдере.
	glm::vec4 shadowParams;
};

// Данные модели (набор дескрипторов 1, binding 0).
struct GpuModelBlock {
	glm::mat4 model;
	glm::mat4 normalMatrix;
	glm::vec4 albedo;
	glm::vec4 specular;
};

// Элемент storage-буфера точечных источников.
struct GpuPointLight {
	glm::vec4 positionRange;
	glm::vec4 colorIntensity;
};

// Элемент storage-буфера прожекторных источников.
struct GpuSpotLight {
	glm::vec4 positionRange;
	glm::vec4 directionCosOuter;
	glm::vec4 colorIntensity;
	glm::vec4 innerCos;
};

// Push-константы эффекта картины: включение анаглифа, время, сила и
// амплитуда пульсации смещения глаз. Раскладка совпадает с EffectBlock
// в picture.frag.
struct GpuEffectPush {
	glm::vec4 anaglyph;
};

// Раскладки структур должны совпадать с раскладкой в шейдерах.
static_assert(sizeof(GpuSceneBlock) == 224, "раскладка SceneBlock разошлась с шейдером");
static_assert(sizeof(GpuModelBlock) == 160, "раскладка ModelBlock разошлась с шейдером");
static_assert(sizeof(GpuPointLight) == 32, "раскладка PointLight разошлась с шейдером");
static_assert(sizeof(GpuSpotLight) == 64, "раскладка SpotLight разошлась с шейдером");
static_assert(sizeof(GpuEffectPush) == 16, "раскладка EffectBlock разошлась с шейдером");

// ---------------------------------------------------------------------------
// Параметры сцены
// ---------------------------------------------------------------------------

// Число слотов под модели в общем uniform-буфере: каждый слот хранит
// матрицу трансформации и материал одного объекта.
constexpr uint32_t maxModelSlots = 128;

// Максимальное число материалов (наборов дескрипторов с текстурами).
constexpr uint32_t maxMaterials = 32;

// Папка с текстурами, загружаемыми при старте.
constexpr char texturesDirectory[] = "assets/textures";

// Габариты сцены.
constexpr float floorHalfSize = 14.0f;
constexpr float spiralBaseHeight = 1.6f;
constexpr float spiralHalfHeight = 1.6f;
constexpr float maxOrbitRadius = 5.0f;
constexpr float minSpiralTurns = 0.5f;

constexpr float pi = std::numbers::pi_v<float>;

// Состояние сцены, изменяемое из интерфейса.
struct SceneState {
	// Рассеянный (ambient) свет.
	glm::vec3 ambientColor{0.14f, 0.15f, 0.2f};
	float ambientIntensity{1.0f};

	// Направленный источник: направление задано к источнику.
	glm::vec3 directionalColor{1.0f, 0.96f, 0.88f};
	float directionalIntensity{2.4f};
	float directionalYawDegrees{0.0f};
	float directionalPitchDegrees{55.0f};

	// Материалы объектов по модели Блинна-Фонга. Альбедо работает как тон
	// поверх текстуры: белый тон оставляет текстуру без искажений.
	Material pyramidMaterial{ glm::vec3{ 1.0f, 1.0f, 1.0f } };

	// Пол чуть темнее и холоднее, чтобы его освещение читалось иначе,
	// чем освещение пирамиды.
	Material floorMaterial{ glm::vec3{ 0.85f, 0.87f, 0.9f },
	                        glm::vec3{ 0.15f, 0.15f, 0.16f }, 24.0f };

	// Материал стены.
	Material wallMaterial{ glm::vec3{ 0.95f, 0.95f, 0.95f },
	                       glm::vec3{ 0.2f, 0.2f, 0.2f }, 16.0f };

	// Материал картины: тон почти белый, анаглиф включается push-константой.
	Material pictureMaterial{ glm::vec3{ 1.0f, 1.0f, 1.0f },
	                          glm::vec3{ 0.1f, 0.1f, 0.1f }, 8.0f };

	// Выбранные индексы текстур в списке загруженных.
	int pyramidTextureIndex = 0;
	int floorTextureIndex = 0;
	int wallTextureIndex = 0;
	int pictureTextureIndex = 0;

	// Анаглифное сэмплирование картины: включается push-константой.
	bool pictureAnaglyphEnabled = true;
	float anaglyphStrength = 0.02f;
	float anaglyphPulse = 0.8f;

	// Визуализация источников света.
	bool showLightVisualization{true};

	// Карта теней: площадь, которую покрывает ортографическая проекция
	// солнца (полуразмер в мировых единицах), и сдвиг глубины.
	bool shadowsEnabled{true};
	float shadowAreaHalfSize{12.0f};
	// Сдвиг глубины в шейдере: прибавляется к сравниваемой глубине.
	float shadowDepthBias{0.0008f};
	// Сдвиг глубины растеризатора при записи карты теней.
	float shadowRasterBias{0.6f};
	float shadowRasterSlopeBias{1.2f};

	// Анимация объекта (наследие лабораторной №1).
	bool animationPaused = false;
	float animationTime = 0.0f;
	float animationSpeed = 1.0f;
	float orbitRadius = 1.5f;
	float spiralTurns = 2.0f;
	glm::vec3 objectPosition{0.0f, 0.0f, 0.0f};
	glm::vec3 objectRotationDegrees{0.0f, 0.0f, 0.0f};
	glm::vec3 objectScale{1.0f};
};

SceneState state;
Camera camera;
std::vector<PointLight> pointLights;
std::vector<SpotLight> spotLights;

// ---------------------------------------------------------------------------
// Геометрия
// ---------------------------------------------------------------------------

// Нормаль грани вычисляется процедурно из положения вершин: при заданном
// ниже порядке обхода cross(v0 - v1, v2 - v1) смотрит наружу фигуры.
glm::vec3 faceNormal(const glm::vec3& v0, const glm::vec3& v1, const glm::vec3& v2) {
	return glm::normalize(glm::cross(v0 - v1, v2 - v1));
}

void pushTriangle(std::vector<Vertex>& out, const glm::vec3& a, const glm::vec3& b,
                  const glm::vec3& c) {
	const glm::vec3 normal = faceNormal(a, b, c);

	out.push_back(Vertex{ {a.x, a.y, a.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	out.push_back(Vertex{ {b.x, b.y, b.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	out.push_back(Vertex{ {c.x, c.y, c.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
}

// Квад: origin — угол, u и v — стороны. Наружная нормаль получается, если
// cross(u, v) направлен внутрь фигуры. Текстурные координаты натягивают
// текстуру на квад целиком: (0,0) в углу origin, (1,1) в противоположном.
void pushQuad(std::vector<Vertex>& out, const glm::vec3& origin, const glm::vec3& u,
              const glm::vec3& v) {
	const glm::vec3 p0 = origin;
	const glm::vec3 p1 = origin + u;
	const glm::vec3 p2 = origin + u + v;
	const glm::vec3 p3 = origin + v;

	const glm::vec3 normal = faceNormal(p0, p1, p2);

	out.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	out.push_back(Vertex{ {p1.x, p1.y, p1.z}, {normal.x, normal.y, normal.z}, {1.0f, 0.0f} });
	out.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {1.0f, 1.0f} });
	out.push_back(Vertex{ {p3.x, p3.y, p3.z}, {normal.x, normal.y, normal.z}, {0.0f, 1.0f} });
	out.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	out.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {1.0f, 1.0f} });
}

// Пирамида из лабораторной №1: четыре боковые грани и дно. Порядок обхода
// вершин совпадает с индексным буфером из лабораторной №1. Текстурные
// координаты боковых граней натягивают текстуру на треугольник: основание
// грани — нижний край текстуры, вершина пирамиды — верхний.
std::vector<Vertex> makePyramid(float halfSize, float height) {
	const glm::vec3 v0{ halfSize, -halfSize, halfSize };
	const glm::vec3 v1{ halfSize, -halfSize, -halfSize };
	const glm::vec3 v2{ -halfSize, -halfSize, -halfSize };
	const glm::vec3 v3{ -halfSize, -halfSize, halfSize };
	const glm::vec3 v4{ 0.0f, height - halfSize, 0.0f };

	const glm::vec2 t0{ 0.0f, 0.0f };
	const glm::vec2 t1{ 1.0f, 0.0f };
	const glm::vec2 t2{ 0.5f, 1.0f };

	std::vector<Vertex> vertices;
	vertices.reserve(18);

	auto pushTexturedTriangle = [&vertices](const glm::vec3& a, const glm::vec3& b,
	                                        const glm::vec3& c, const glm::vec2& ta,
	                                        const glm::vec2& tb, const glm::vec2& tc) {
		const glm::vec3 normal = faceNormal(a, b, c);

		vertices.push_back(
			Vertex{ {a.x, a.y, a.z}, {normal.x, normal.y, normal.z}, {ta.x, ta.y} });
		vertices.push_back(
			Vertex{ {b.x, b.y, b.z}, {normal.x, normal.y, normal.z}, {tb.x, tb.y} });
		vertices.push_back(
			Vertex{ {c.x, c.y, c.z}, {normal.x, normal.y, normal.z}, {tc.x, tc.y} });
	};

	pushTexturedTriangle(v4, v0, v3, t2, t0, t1);
	pushTexturedTriangle(v4, v1, v0, t2, t0, t1);
	pushTexturedTriangle(v4, v2, v1, t2, t0, t1);
	pushTexturedTriangle(v4, v3, v2, t2, t0, t1);
	pushTexturedTriangle(v1, v2, v0, t0, t1, t1);
	pushTexturedTriangle(v2, v3, v0, t0, t1, t1);

	return vertices;
}

// Пол: квад в плоскости XZ с нормалью вверх. Текстура тайлится по мировым
// координатам: масштаб задаёт, сколько раз она повторится на всю площадь.
std::vector<Vertex> makeFloor(float halfSize, float textureRepeat) {
	std::vector<Vertex> vertices;
	vertices.reserve(6);

	const glm::vec3 origin{ -halfSize, 0.0f, -halfSize };
	const glm::vec3 u{ 2.0f * halfSize, 0.0f, 0.0f };
	const glm::vec3 v{ 0.0f, 0.0f, 2.0f * halfSize };

	const glm::vec3 p0 = origin;
	const glm::vec3 p1 = origin + u;
	const glm::vec3 p2 = origin + u + v;
	const glm::vec3 p3 = origin + v;

	const glm::vec3 normal{ 0.0f, 1.0f, 0.0f };
	const float repeat = textureRepeat;

	vertices.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	vertices.push_back(Vertex{ {p1.x, p1.y, p1.z}, {normal.x, normal.y, normal.z}, {repeat, 0.0f} });
	vertices.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {repeat, repeat} });
	vertices.push_back(Vertex{ {p3.x, p3.y, p3.z}, {normal.x, normal.y, normal.z}, {0.0f, repeat} });
	vertices.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	vertices.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {repeat, repeat} });

	return vertices;
}

// Стена: вертикальный квад в плоскости XY, нормаль направлена к камере (+Z).
// Текстура тайлится по ширине и высоте стены. Порядок обхода выбран так,
// чтобы нормаль грани смотрела на камеру: иначе грань отсекается как задняя.
std::vector<Vertex> makeWall(float halfWidth, float height, float textureRepeatX,
                             float textureRepeatY) {
	std::vector<Vertex> vertices;
	vertices.reserve(6);

	const glm::vec3 origin{ -halfWidth, 0.0f, 0.0f };
	const glm::vec3 u{ 2.0f * halfWidth, 0.0f, 0.0f };
	const glm::vec3 v{ 0.0f, height, 0.0f };

	const glm::vec3 p0 = origin;
	const glm::vec3 p1 = origin + u;
	const glm::vec3 p2 = origin + u + v;
	const glm::vec3 p3 = origin + v;

	const glm::vec3 normal{ 0.0f, 0.0f, 1.0f };

	vertices.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, textureRepeatY} });
	vertices.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {textureRepeatX, 0.0f} });
	vertices.push_back(Vertex{ {p1.x, p1.y, p1.z}, {normal.x, normal.y, normal.z}, {textureRepeatX, textureRepeatY} });
	vertices.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, textureRepeatY} });
	vertices.push_back(Vertex{ {p3.x, p3.y, p3.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	vertices.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {textureRepeatX, 0.0f} });

	return vertices;
}

// Картина: прямоугольный квад на стене, текстура натянута целиком.
// Порядок обхода совпадает со стеной: нормаль смотрит на камеру.
std::vector<Vertex> makePicture(float halfWidth, float height) {
	std::vector<Vertex> vertices;
	vertices.reserve(6);

	const glm::vec3 origin{ -halfWidth, 0.0f, 0.0f };
	const glm::vec3 u{ 2.0f * halfWidth, 0.0f, 0.0f };
	const glm::vec3 v{ 0.0f, height, 0.0f };

	const glm::vec3 p0 = origin;
	const glm::vec3 p1 = origin + u;
	const glm::vec3 p2 = origin + u + v;
	const glm::vec3 p3 = origin + v;

	const glm::vec3 normal{ 0.0f, 0.0f, 1.0f };

	vertices.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, 1.0f} });
	vertices.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {1.0f, 0.0f} });
	vertices.push_back(Vertex{ {p1.x, p1.y, p1.z}, {normal.x, normal.y, normal.z}, {1.0f, 1.0f} });
	vertices.push_back(Vertex{ {p0.x, p0.y, p0.z}, {normal.x, normal.y, normal.z}, {0.0f, 1.0f} });
	vertices.push_back(Vertex{ {p3.x, p3.y, p3.z}, {normal.x, normal.y, normal.z}, {0.0f, 0.0f} });
	vertices.push_back(Vertex{ {p2.x, p2.y, p2.z}, {normal.x, normal.y, normal.z}, {1.0f, 0.0f} });

	return vertices;
}

// Куб для визуализации источников света: единичный, центр в начале координат.
std::vector<Vertex> makeCube() {
	constexpr float h = 0.5f;

	std::vector<Vertex> vertices;
	vertices.reserve(36);

	// +X
	pushQuad(vertices, { h, -h, -h }, { 0.0f, 0.0f, 2.0f * h }, { 0.0f, 2.0f * h, 0.0f });
	// -X
	pushQuad(vertices, { -h, -h, -h }, { 0.0f, 2.0f * h, 0.0f }, { 0.0f, 0.0f, 2.0f * h });
	// +Y
	pushQuad(vertices, { -h, h, -h }, { 2.0f * h, 0.0f, 0.0f }, { 0.0f, 0.0f, 2.0f * h });
	// -Y
	pushQuad(vertices, { -h, -h, -h }, { 0.0f, 0.0f, 2.0f * h }, { 2.0f * h, 0.0f, 0.0f });
	// +Z
	pushQuad(vertices, { -h, -h, h }, { 0.0f, 2.0f * h, 0.0f }, { 2.0f * h, 0.0f, 0.0f });
	// -Z
	pushQuad(vertices, { -h, -h, -h }, { 2.0f * h, 0.0f, 0.0f }, { 0.0f, 2.0f * h, 0.0f });

	return vertices;
}

// Конус с вершиной в начале координат и осью вдоль +Z: используется для
// визуализации направления и угла прожекторного источника. Текстурные
// координаты не используются: фигуры визуализации рисуются без текстур.
std::vector<Vertex> makeCone(int segments) {
	std::vector<Vertex> vertices;
	vertices.reserve(static_cast<size_t>(segments) * 6);

	for (int i = 0; i < segments; ++i) {
		const float a0 = 2.0f * pi * float(i) / float(segments);
		const float a1 = 2.0f * pi * float(i + 1) / float(segments);

		const glm::vec3 p0{ std::cos(a0), std::sin(a0), 1.0f };
		const glm::vec3 p1{ std::cos(a1), std::sin(a1), 1.0f };

		// Боковая поверхность: нормаль смотрит наружу и назад к вершине.
		pushTriangle(vertices, { 0.0f, 0.0f, 0.0f }, p0, p1);
		// Основание: нормаль смотрит вдоль +Z.
		pushTriangle(vertices, { 0.0f, 0.0f, 1.0f }, p1, p0);
	}

	return vertices;
}

// ---------------------------------------------------------------------------
// Ресурсы Vulkan
// ---------------------------------------------------------------------------

Mesh pyramidMesh;
Mesh floorMesh;
Mesh wallMesh;
Mesh pictureMesh;
Mesh cubeMesh;
Mesh coneMesh;

VkDescriptorPool descriptorPool;
VkDescriptorSetLayout sceneSetLayout;
VkDescriptorSetLayout modelSetLayout;
VkDescriptorSet sceneDescriptorSet;

VkPipelineLayout pipelineLayout;
VkPipeline scenePipeline;
VkPipeline picturePipeline;
VkPipeline unlitPipeline;
VkPipeline unlitBlendPipeline;

// Конвейер прохода карты теней: только вершинный шейдер, динамический
// рендеринг без VkRenderPass. Собственная раскладка: набор сцены и набор
// модели, push-констант нет.
VkPipelineLayout shadowPipelineLayout;
VkPipeline shadowPipeline;

HostBuffer sceneUniformBuffer;
HostBuffer modelUniformBuffer;
HostBuffer pointLightBuffer;
HostBuffer spotLightBuffer;

// Одноразовый command pool: команды копирования в VRAM выполняются и
// завершаются до входа в основной цикл.
VkCommandPool transferCommandPool = VK_NULL_HANDLE;

// Загруженные текстуры и материалы. Каждый материал — свой набор
// дескрипторов с кортежем изображение-сэмплер.
std::vector<Texture> textures;
std::vector<TexturedMaterial> materials;

// Резервный материал для объектов без текстуры (фигуры визуализации
// источников): набор дескрипторов с той же раскладкой, что у материалов.
VkDescriptorSet fallbackMaterialSet = VK_NULL_HANDLE;

// Шаг между слотами общего буфера моделей. Динамическое смещение
// дескриптора должно быть кратно ограничению драйвера, поэтому шаг
// вычисляется по нему в createDescriptorData.
VkDeviceSize modelSlotStride = 256;

// ---------------------------------------------------------------------------
// Вспомогательные функции
// ---------------------------------------------------------------------------

std::vector<char> readFile(const std::string& path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file) {
		std::cerr << "Failed to open file: " << path << '\n';
		return {};
	}

	const size_t fileSize = static_cast<size_t>(file.tellg());
	std::vector<char> buffer(fileSize);
	file.seekg(0);
	file.read(buffer.data(), static_cast<std::streamsize>(fileSize));

	return buffer;
}

VkShaderModule createShaderModule(const std::vector<char>& shaderCode) {
	if (shaderCode.empty()) {
		return VK_NULL_HANDLE;
	}

	VkShaderModuleCreateInfo shaderModuleCreateInfo{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = shaderCode.size(),
		.pCode = reinterpret_cast<const uint32_t*>(shaderCode.data())
	};

	VkShaderModule shaderModule = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &shaderModuleCreateInfo, nullptr,
	                         &shaderModule) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module\n";
		return VK_NULL_HANDLE;
	}

	return shaderModule;
}

// Буфер, доступный CPU: память выделяется VMA (HOST_VISIBLE | HOST_COHERENT),
// данные копируются в отображённую память.
bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                      HostBuffer& out) {
	(void)data;
	const VkBufferCreateInfo bufferInfo{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE
	};

	const VmaAllocationCreateInfo allocInfo{
		.usage = VMA_MEMORY_USAGE_CPU_ONLY
	};

	if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &out.buffer,
	                    &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate buffer\n";
		return false;
	}

	out.capacity = size;

	if (vmaMapMemory(context.allocator, out.allocation, &out.mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map buffer memory\n";
		vmaDestroyBuffer(context.allocator, out.buffer, out.allocation);
		out.buffer = VK_NULL_HANDLE;
		out.allocation = VmaAllocation{};
		out.capacity = 0;
		return false;
	}

	// Память отображена постоянно: uniform и storage буферы обновляются
	// каждый кадр, а HOST_COHERENT избавляет от явных сбросов кэша.
	return true;
}

void destroyHostBuffer(HostBuffer& buffer) {
	if (buffer.buffer == VK_NULL_HANDLE) {
		return;
	}

	if (buffer.mapped != nullptr) {
		vmaUnmapMemory(context.allocator, buffer.allocation);
		buffer.mapped = nullptr;
	}

	vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
	buffer.buffer = VK_NULL_HANDLE;
	buffer.allocation = VmaAllocation{};
	buffer.capacity = 0;
}

// Буфер в VRAM: память DEVICE_LOCAL, данные попадают туда копированием
// из staging-буфера командами GPU.
bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                        DeviceBuffer& out) {
	const VkBufferCreateInfo bufferInfo{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE
	};

	const VmaAllocationCreateInfo allocInfo{
		.usage = VMA_MEMORY_USAGE_GPU_ONLY
	};

	if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocInfo, &out.buffer,
	                    &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate device buffer\n";
		return false;
	}

	out.capacity = size;

	// Staging-буфер: HOST_VISIBLE, служит источником для копирования.
	const VkBufferCreateInfo stagingInfo{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE
	};

	const VmaAllocationCreateInfo stagingAllocInfo{
		.usage = VMA_MEMORY_USAGE_CPU_ONLY
	};

	VkBuffer stagingBuffer = VK_NULL_HANDLE;
	VmaAllocation stagingAllocation{};

	if (vmaCreateBuffer(context.allocator, &stagingInfo, &stagingAllocInfo, &stagingBuffer,
	                    &stagingAllocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate staging buffer\n";
		vmaDestroyBuffer(context.allocator, out.buffer, out.allocation);
		out.buffer = VK_NULL_HANDLE;
		out.allocation = VmaAllocation{};
		out.capacity = 0;
		return false;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(context.allocator, stagingAllocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map staging buffer memory\n";
		vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
		vmaDestroyBuffer(context.allocator, out.buffer, out.allocation);
		out.buffer = VK_NULL_HANDLE;
		out.allocation = VmaAllocation{};
		out.capacity = 0;
		return false;
	}

	std::memcpy(mapped, data, static_cast<size_t>(size));
	vmaUnmapMemory(context.allocator, stagingAllocation);

	// Копирование выполняется одноразовым командным буфером и завершается
	// до возврата из функции: к моменту рисования данные уже в VRAM.
	VkCommandBufferAllocateInfo allocCmdInfo{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = transferCommandPool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1
	};

	VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
	vkAllocateCommandBuffers(context.device, &allocCmdInfo, &commandBuffer);

	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	};
	vkBeginCommandBuffer(commandBuffer, &begin);

	const VkBufferCopy copyRegion{
		.srcOffset = 0,
		.dstOffset = 0,
		.size = size
	};
	vkCmdCopyBuffer(commandBuffer, stagingBuffer, out.buffer, 1, &copyRegion);

	vkEndCommandBuffer(commandBuffer);

	const VkSubmitInfo submit{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &commandBuffer
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);

	vkFreeCommandBuffers(context.device, transferCommandPool, 1, &commandBuffer);
	vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);

	return true;
}

void destroyDeviceBuffer(DeviceBuffer& buffer) {
	if (buffer.buffer == VK_NULL_HANDLE) {
		return;
	}

	vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
	buffer.buffer = VK_NULL_HANDLE;
	buffer.allocation = VmaAllocation{};
	buffer.capacity = 0;
}

bool createMesh(Mesh& mesh, const std::vector<Vertex>& vertices) {
	if (vertices.empty()) {
		return false;
	}

	if (!createDeviceBuffer(vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                        vertices.data(), mesh.buffer)) {
		return false;
	}

	mesh.vertexCount = static_cast<uint32_t>(vertices.size());

	return true;
}

// ---------------------------------------------------------------------------
// Текстуры
// ---------------------------------------------------------------------------

void destroyTexture(Texture& texture);

// Загрузка изображения из файла: пиксели читаются stb_image, копируются
// через staging-буфер в VRAM, затем генерируются мипмапы.
bool createTextureFromFile(const std::string& path, Texture& out) {
	int width = 0;
	int height = 0;
	int channels = 0;

	// stb_image всегда возвращает 8-битный RGB или RGBA, независимо от
	// формата файла: PNG, JPEG, BMP, TGA и другие.
	stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels,
	                            STBI_rgb_alpha);

	if (pixels == nullptr) {
		std::cerr << "Failed to load texture: " << path << " (" << stbi_failure_reason()
		          << ")\n";
		return false;
	}

	// Четыре канала: выравнивание строк изображения совпадает с требованиями
	// Vulkan, отдельная переупаковка пикселей не нужна.
	const VkDeviceSize imageSize =
		static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;

	const uint32_t mipLevels =
		static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1;

	const VkImageCreateInfo imageInfo{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = { static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1 },
		.mipLevels = mipLevels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		         VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
	};

	const VmaAllocationCreateInfo allocInfo{
		.usage = VMA_MEMORY_USAGE_GPU_ONLY
	};

	if (vmaCreateImage(context.allocator, &imageInfo, &allocInfo, &out.image,
	                   &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate texture image: " << path << '\n';
		stbi_image_free(pixels);
		return false;
	}

	out.mipLevels = mipLevels;

	// Staging-буфер с пикселями изображения.
	const VkBufferCreateInfo stagingInfo{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = imageSize,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE
	};

	const VmaAllocationCreateInfo stagingAllocInfo{
		.usage = VMA_MEMORY_USAGE_CPU_ONLY
	};

	VkBuffer stagingBuffer = VK_NULL_HANDLE;
	VmaAllocation stagingAllocation{};

	if (vmaCreateBuffer(context.allocator, &stagingInfo, &stagingAllocInfo, &stagingBuffer,
	                    &stagingAllocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate staging buffer for texture: " << path << '\n';
		stbi_image_free(pixels);
		destroyTexture(out);
		return false;
	}

	void* mapped = nullptr;
	if (vmaMapMemory(context.allocator, stagingAllocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to map staging buffer memory for texture: " << path << '\n';
		vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
		stbi_image_free(pixels);
		destroyTexture(out);
		return false;
	}

	std::memcpy(mapped, pixels, static_cast<size_t>(imageSize));
	vmaUnmapMemory(context.allocator, stagingAllocation);
	stbi_image_free(pixels);

	// Одноразовый командный буфер: копирование пикселей и генерация
	// мипмапов выполняются до возврата из функции.
	VkCommandBufferAllocateInfo allocCmdInfo{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = transferCommandPool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1
	};

	VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
	vkAllocateCommandBuffers(context.device, &allocCmdInfo, &commandBuffer);

	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	};
	vkBeginCommandBuffer(commandBuffer, &begin);

	// Переход в layout приёмника перед копированием.
	const VkImageMemoryBarrier toDstBarrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = out.image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = mipLevels,
			.baseArrayLayer = 0,
			.layerCount = 1
		}
	};

	vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
	                     &toDstBarrier);

	const VkBufferImageCopy copyRegion{
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1
		},
		.imageExtent = { static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1 }
	};

	vkCmdCopyBufferToImage(commandBuffer, stagingBuffer, out.image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyRegion);

	// Генерация мипмапов: каждый уровень копируется из предыдущего командой
	// blit с линейной фильтрацией. Попутно каждый уровень переводится в
	// layout шейдерного чтения.
	int32_t mipWidth = width;
	int32_t mipHeight = height;

	for (uint32_t i = 1; i < mipLevels; ++i) {
		const VkImageMemoryBarrier toSrcBarrier{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = out.image,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = i - 1,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1
			}
		};

		vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
		                     &toSrcBarrier);

		const VkImageBlit blit{
			.srcSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = i - 1,
				.baseArrayLayer = 0,
				.layerCount = 1
			},
			.srcOffsets = { { 0, 0, 0 }, { mipWidth, mipHeight, 1 } },
			.dstSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = i,
				.baseArrayLayer = 0,
				.layerCount = 1
			},
			.dstOffsets = { { 0, 0, 0 }, { mipWidth > 1 ? mipWidth / 2 : 1,
			                               mipHeight > 1 ? mipHeight / 2 : 1, 1 } }
		};

		vkCmdBlitImage(commandBuffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		               out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
		               VK_FILTER_LINEAR);

		mipWidth = std::max(mipWidth / 2, 1);
		mipHeight = std::max(mipHeight / 2, 1);
	}

	// Все уровни переводятся в layout шейдерного чтения: уровни до
	// последнего уже в TRANSFER_SRC, последний — в TRANSFER_DST.
	// UNIFORM-барьер с oldLayout UNDEFINED сбрасывает содержимое уровней,
	// поэтому каждый уровень переводится отдельным барьером из его текущего
	// layout.
	for (uint32_t i = 0; i < mipLevels; ++i) {
		const bool isLast = i == mipLevels - 1;

		const VkImageMemoryBarrier toShaderBarrier{
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = isLast ? VkAccessFlags{ VK_ACCESS_TRANSFER_WRITE_BIT }
			                        : VkAccessFlags{ VK_ACCESS_TRANSFER_READ_BIT },
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout = isLast ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
			                    : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = out.image,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = i,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1
			}
		};

		vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
		                     nullptr, 1, &toShaderBarrier);
	}

	vkEndCommandBuffer(commandBuffer);

	const VkSubmitInfo submit{
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &commandBuffer
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);

	vkFreeCommandBuffers(context.device, transferCommandPool, 1, &commandBuffer);
	vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);

	// Представление изображения: все мипмапы, доступ шейдерному чтению.
	const VkImageViewCreateInfo viewInfo{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = mipLevels,
			.baseArrayLayer = 0,
			.layerCount = 1
		}
	};

	if (vkCreateImageView(context.device, &viewInfo, nullptr, &out.view) != VK_SUCCESS) {
		std::cerr << "Failed to create texture image view: " << path << '\n';
		destroyTexture(out);
		return false;
	}

	// Сэмплер: трилинейная фильтрация с мипмапами, повтор текстуры по краям
	// — тайлинг пола и стен опирается на координаты за пределами [0, 1].
	const VkSamplerCreateInfo samplerInfo{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.minLod = 0.0f,
		.maxLod = static_cast<float>(mipLevels)
	};

	if (vkCreateSampler(context.device, &samplerInfo, nullptr, &out.sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create texture sampler: " << path << '\n';
		destroyTexture(out);
		return false;
	}

	return true;
}

void destroyTexture(Texture& texture) {
	if (texture.sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture.sampler, nullptr);
		texture.sampler = VK_NULL_HANDLE;
	}

	if (texture.view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, texture.view, nullptr);
		texture.view = VK_NULL_HANDLE;
	}

	if (texture.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		texture.image = VK_NULL_HANDLE;
		texture.allocation = VmaAllocation{};
	}

	texture.mipLevels = 1;
}

// ---------------------------------------------------------------------------
// Траектория объекта
// ---------------------------------------------------------------------------

// Точка траектории для прогресса p в диапазоне [0, 1].
glm::vec3 trajectoryPoint(float progress) {
	const float angle = progress * 2.0f * pi * state.spiralTurns;

	return {
		std::cos(angle) * state.orbitRadius,
		spiralBaseHeight + std::sin(progress * pi) * spiralHalfHeight,
		std::sin(angle) * state.orbitRadius,
	};
}

// Касательная к траектории — производная точки по прогрессу, без нормировки.
glm::vec3 trajectoryTangent(float progress) {
	const float angle = progress * 2.0f * pi * state.spiralTurns;
	const float angularSpeed = 2.0f * pi * state.spiralTurns;

	return {
		-std::sin(angle) * state.orbitRadius * angularSpeed,
		std::cos(progress * pi) * pi * spiralHalfHeight,
		std::cos(angle) * state.orbitRadius * angularSpeed,
	};
}

// За цикл объект обходит окружность ровно spiralTurns раз, поэтому длина
// пути постоянна и скорость не зависит от радиуса и числа витков.
float cycleDuration() {
	const float pathLength = 2.0f * pi * state.orbitRadius * state.spiralTurns;
	const float speed = std::max(state.animationSpeed, 0.01f);

	return std::max(pathLength / speed, 0.05f);
}

// Матрица трансформации главного объекта: движение по траектории плюс
// пользовательский поворот и масштаб.
glm::mat4 pyramidModelMatrix() {
	const float progress = state.animationTime / cycleDuration();

	const glm::vec3 orbitOffset = trajectoryPoint(progress);
	const glm::vec3 tangent = glm::normalize(trajectoryTangent(progress));

	// Горизонтальное направление от объекта к оси траектории.
	glm::vec3 inward = glm::vec3(
		state.objectPosition.x - orbitOffset.x,
		0.0f,
		state.objectPosition.z - orbitOffset.z
	);

	if (glm::dot(inward, inward) < 1e-8f) {
		inward = glm::vec3(0.0f, 0.0f, -1.0f);
	} else {
		inward = glm::normalize(inward);
	}

	const glm::vec3 side = glm::normalize(glm::cross(tangent, inward));

	// Локальная +Y смотрит вдоль движения, диагональ (X+Z)/√2 — на ось.
	// Определитель матрицы равен +1, поэтому отсечение граней не инвертируется.
	constexpr float invSqrt2 = 0.70710678118654752f;

	const glm::mat4 orientation{
		glm::vec4((inward + side) * invSqrt2, 0.0f),
		glm::vec4(tangent, 0.0f),
		glm::vec4((inward - side) * invSqrt2, 0.0f),
		glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)
	};

	glm::mat4 local = glm::mat4(1.0f);
	local = glm::scale(local, state.objectScale);
	local = glm::rotate(local, glm::radians(state.objectRotationDegrees.x), glm::vec3(1.0f, 0.0f, 0.0f));
	local = glm::rotate(local, glm::radians(state.objectRotationDegrees.y), glm::vec3(0.0f, 1.0f, 0.0f));
	local = glm::rotate(local, glm::radians(state.objectRotationDegrees.z), glm::vec3(0.0f, 0.0f, 1.0f));

	return glm::translate(glm::mat4(1.0f), state.objectPosition + orbitOffset) * orientation * local;
}

// ---------------------------------------------------------------------------
// Направления источников света
// ---------------------------------------------------------------------------

// Направление по азимуту и тангажу: азимут 0 смотрит вдоль -Z, положительный
// тангаж поднимает направление вверх.
glm::vec3 directionFromAngles(float yawDegrees, float pitchDegrees) {
	const float yaw = glm::radians(yawDegrees);
	const float pitch = glm::radians(pitchDegrees);

	return glm::normalize(glm::vec3{
		std::sin(yaw) * std::cos(pitch),
		std::sin(pitch),
		-std::cos(yaw) * std::cos(pitch)
	});
}

// Матрица вида-проекции солнца для карты теней. Вид строится LookAt из
// точки над сценой вдоль направления к источнику, проекция —
// ортографическая: направленный источник не имеет перспективы.
glm::mat4 lightViewProjectionMatrix() {
	const glm::vec3 toLight =
		directionFromAngles(state.directionalYawDegrees, state.directionalPitchDegrees);

	// Центр области теней: сцена стоит в начале координат, пол — в плоскости
	// Y = 0. Камера солнца отодвинута назад по направлению к источнику.
	const glm::vec3 center{ 0.0f, 0.0f, 0.0f };
	const glm::vec3 eye = center + toLight * 40.0f;

	// Если солнце смотрит строго вниз, мировая ось Y вырождается как «вверх»:
	// подставляем ось Z.
	glm::vec3 up{ 0.0f, 1.0f, 0.0f };
	if (std::abs(glm::dot(toLight, up)) > 0.999f) {
		up = glm::vec3(0.0f, 0.0f, 1.0f);
	}

	const glm::mat4 lightView = glm::lookAt(eye, center, up);

	const float halfSize = std::max(state.shadowAreaHalfSize, 0.5f);

	// Ортографическая проекция покрывает квадрат halfSize вокруг центра.
	// Дальность по глубине выбрана с запасом: сцена невысокая, а карта
	// теней должна захватывать и объекты над полом.
	glm::mat4 lightProjection = glm::ortho(-halfSize, halfSize, -halfSize, halfSize,
	                                       0.1f, 100.0f);

	// Ось Y в NDC Vulkan направлена вниз: отражение выполняется в проекции,
	// как и для основной камеры, чтобы winding совпадал с основным конвейером.
	lightProjection[1][1] *= -1.0f;

	return lightProjection * lightView;
}

// ---------------------------------------------------------------------------
// Пайплайны
// ---------------------------------------------------------------------------

const VkVertexInputBindingDescription vertexBindingDescription{
	.binding = 0,
	.stride = sizeof(Vertex),
	.inputRate = VK_VERTEX_INPUT_RATE_VERTEX
};

const VkVertexInputAttributeDescription vertexAttributeDescriptions[] = {
	{
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position)
	},
	{
		.location = 1,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, normal)
	},
	{
		.location = 2,
		.binding = 0,
		.format = VK_FORMAT_R32G32_SFLOAT,
		.offset = offsetof(Vertex, uv)
	},
};

bool createDescriptorLayouts() {
	const VkDescriptorSetLayoutBinding sceneBindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
		},
		// Карта теней: кортеж изображение-сэмплер с сэмплером сравнения.
		// Читается основными фрагментными шейдерами.
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
		},
	};

	const VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = static_cast<uint32_t>(std::size(sceneBindings)),
		.pBindings = sceneBindings
	};

	if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr,
	                                &sceneSetLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout for the scene\n";
		return false;
	}

	// Набор дескрипторов модели: данные о трансформации и материале одного
	// объекта (динамическое смещение в общем буфере) и кортеж
	// изображение-сэмплер с альбедо-текстурой материала.
	const VkDescriptorSetLayoutBinding modelBindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT
		}
	};

	const VkDescriptorSetLayoutCreateInfo modelLayoutInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = static_cast<uint32_t>(std::size(modelBindings)),
		.pBindings = modelBindings
	};

	if (vkCreateDescriptorSetLayout(context.device, &modelLayoutInfo, nullptr,
	                                &modelSetLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout for the model\n";
		return false;
	}

	return true;
}

bool createDescriptorPoolAndSets() {
	// Пул рассчитан на набор сцены и по одному набору на каждый материал:
	// каждый материал привязывает динамический uniform-буфер и свою
	// текстуру.
	const VkDescriptorPoolSize poolSizes[] = {
		// Набор дескрипторов сцены: uniform-буфер параметров сцены.
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1
		},
		// Динамический uniform-буфер: один дескриптор в каждом наборе
		// материала.
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = maxMaterials
		},
		{
			.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 2
		},
		// Карта теней: один кортеж изображение-сэмплер в наборе сцены.
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1
		},
		// Кортеж изображение-сэмплер: по одному в каждом наборе материала.
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = maxMaterials
		},
	};

	const VkDescriptorPoolCreateInfo poolInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1 + maxMaterials,
		.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes)),
		.pPoolSizes = poolSizes
	};

	if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	const VkDescriptorSetLayout sceneLayouts[] = { sceneSetLayout };

	const VkDescriptorSetAllocateInfo sceneSetInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptorPool,
		.descriptorSetCount = 1,
		.pSetLayouts = sceneLayouts
	};

	if (vkAllocateDescriptorSets(context.device, &sceneSetInfo, &sceneDescriptorSet) !=
	    VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor sets\n";
		return false;
	}

	return true;
}

// Выделение набора дескрипторов для материала и привязка кортежа
// изображение-сэмплер. Динамический uniform-буфер свойств модели привязан
// в том же наборе: все объекты с этим материалом читают свойства из
// общего буфера через динамическое смещение.
bool createMaterialDescriptorSet(const Texture& texture, VkDescriptorSet& out) {
	const VkDescriptorSetLayout layouts[] = { modelSetLayout };

	const VkDescriptorSetAllocateInfo setInfo{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptorPool,
		.descriptorSetCount = 1,
		.pSetLayouts = layouts
	};

	if (vkAllocateDescriptorSets(context.device, &setInfo, &out) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set for material\n";
		return false;
	}

	const VkDescriptorBufferInfo modelUniformInfo{
		.buffer = modelUniformBuffer.buffer,
		.offset = 0,
		.range = sizeof(GpuModelBlock)
	};

	const VkDescriptorImageInfo imageInfo{
		.sampler = texture.sampler,
		.imageView = texture.view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = out,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &modelUniformInfo
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = out,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &imageInfo
		}
	};

	vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(std::size(writes)), writes,
	                       0, nullptr);

	return true;
}

// Запись дескриптора storage-буфера. Вызывается при пересоздании буфера.
void writeStorageDescriptor(uint32_t binding, const HostBuffer& buffer) {
	if (buffer.buffer == VK_NULL_HANDLE) {
		return;
	}

	const VkDescriptorBufferInfo bufferInfo{
		.buffer = buffer.buffer,
		.offset = 0,
		.range = buffer.capacity
	};

	const VkWriteDescriptorSet write{
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = sceneDescriptorSet,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &bufferInfo
	};

	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

bool createDescriptorData() {
	// Шаг слота общего буфера моделей должен быть кратен ограничению драйвера
	// на смещение динамического uniform-буфера.
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);

	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	modelSlotStride = ((sizeof(GpuModelBlock) + alignment - 1) / alignment) * alignment;

	// Uniform-буфер сцены.
	if (!createHostBuffer(sizeof(GpuSceneBlock), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                      nullptr, sceneUniformBuffer)) {
		return false;
	}

	// Общий буфер моделей: каждая модель занимает свой слот.
	if (!createHostBuffer(maxModelSlots * modelSlotStride,
	                      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
	                      modelUniformBuffer)) {
		return false;
	}

	// Storage-буферы источников света создаются с минимальным размером,
	// чтобы дескриптор всегда ссылался на валидный буфер.
	if (!createHostBuffer(sizeof(GpuPointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                      nullptr, pointLightBuffer)) {
		return false;
	}

	if (!createHostBuffer(sizeof(GpuSpotLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                      nullptr, spotLightBuffer)) {
		return false;
	}

	const VkDescriptorBufferInfo sceneUniformInfo{
		.buffer = sceneUniformBuffer.buffer,
		.offset = 0,
		.range = sizeof(GpuSceneBlock)
	};

	// Карта теней привязывается к набору сцены: изображение глубины и
	// сэмплер сравнения. Layout — только чтение глубины.
	const VkDescriptorImageInfo shadowInfo{
		.sampler = context.shadow_sampler,
		.imageView = context.shadow_image_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = sceneDescriptorSet,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &sceneUniformInfo
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = sceneDescriptorSet,
			.dstBinding = 3,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &shadowInfo
		},
	};

	vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(std::size(writes)), writes,
	                        0, nullptr);

	writeStorageDescriptor(1, pointLightBuffer);
	writeStorageDescriptor(2, spotLightBuffer);

	return true;
}

bool createPipelineLayout() {
	// Push-константы включают анаглифное сэмплирование картины: флаг,
	// время и параметры эффекта передаются без uniform-буферов.
	const VkPushConstantRange pushConstantRange{
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(GpuEffectPush)
	};

	const VkDescriptorSetLayout layouts[] = { sceneSetLayout, modelSetLayout };

	const VkPipelineLayoutCreateInfo layoutInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = layouts,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pushConstantRange
	};

	if (vkCreatePipelineLayout(context.device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		return false;
	}

	return true;
}

// Создание графического пайплайна. Общая часть: одинаковые состояния
// вершинных данных, отсечения, глубины и динамических областей.
bool createGraphicsPipeline(VkShaderModule vertexModule, VkShaderModule fragmentModule,
                            VkPipeline& pipeline) {
	if (vertexModule == VK_NULL_HANDLE || fragmentModule == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertexModule,
			.pName = "main"
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragmentModule,
			.pName = "main"
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertexInput{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertexBindingDescription,
		.vertexAttributeDescriptionCount =
			static_cast<uint32_t>(std::size(vertexAttributeDescriptions)),
		.pVertexAttributeDescriptions = vertexAttributeDescriptions
	};

	const VkPipelineInputAssemblyStateCreateInfo inputAssembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE
	};

	const VkPipelineViewportStateCreateInfo viewportState{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1
	};

	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		// Ось Y отражается в матрице проекции, поэтому winding инвертирован.
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f
	};

	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE
	};

	const VkPipelineDepthStencilStateCreateInfo depthStencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS
	};

	const VkPipelineColorBlendAttachmentState colorBlendAttachment{
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
	};

	const VkPipelineColorBlendStateCreateInfo colorBlend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &colorBlendAttachment
	};

	const std::vector<VkDynamicState> dynamicStates = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR
	};

	const VkPipelineDynamicStateCreateInfo dynamicState{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
		.pDynamicStates = dynamicStates.data()
	};

	const VkGraphicsPipelineCreateInfo pipelineInfo{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertexInput,
		.pInputAssemblyState = &inputAssembly,
		.pViewportState = &viewportState,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depthStencil,
		.pColorBlendState = &colorBlend,
		.pDynamicState = &dynamicState,
		.layout = pipelineLayout,
		.renderPass = context.render_pass,
		.subpass = 0,
		.basePipelineHandle = VK_NULL_HANDLE
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr,
	                              &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

// Пайплайн прозрачной геометрии визуализации: постоянный цвет, альфа
// смешивание, запись в буфер глубины отключена, задние грани не отсекаются,
// чтобы объём конуса читался целиком.
bool createBlendPipeline(VkShaderModule vertexModule, VkShaderModule fragmentModule) {
	if (vertexModule == VK_NULL_HANDLE || fragmentModule == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertexModule,
			.pName = "main"
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragmentModule,
			.pName = "main"
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertexInput{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertexBindingDescription,
		.vertexAttributeDescriptionCount =
			static_cast<uint32_t>(std::size(vertexAttributeDescriptions)),
		.pVertexAttributeDescriptions = vertexAttributeDescriptions
	};

	const VkPipelineInputAssemblyStateCreateInfo inputAssembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE
	};

	const VkPipelineViewportStateCreateInfo viewportState{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1
	};

	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		// Задние грани отсекаются: иначе каждая грань конуса рисуется
		// дважды (ближняя и дальняя поверхность), прозрачность складывается
		// в несколько слоёв, и конус выглядит плотным пятном.
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f
	};

	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE
	};

	const VkPipelineDepthStencilStateCreateInfo depthStencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_FALSE,
		.depthCompareOp = VK_COMPARE_OP_LESS
	};

	const VkPipelineColorBlendAttachmentState colorBlendAttachment{
		.blendEnable = VK_TRUE,
		.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
		.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
		.colorBlendOp = VK_BLEND_OP_ADD,
		.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
		.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
		.alphaBlendOp = VK_BLEND_OP_ADD,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT
	};

	const VkPipelineColorBlendStateCreateInfo colorBlend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &colorBlendAttachment
	};

	const std::vector<VkDynamicState> dynamicStates = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR
	};

	const VkPipelineDynamicStateCreateInfo dynamicState{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
		.pDynamicStates = dynamicStates.data()
	};

	const VkGraphicsPipelineCreateInfo pipelineInfo{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertexInput,
		.pInputAssemblyState = &inputAssembly,
		.pViewportState = &viewportState,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depthStencil,
		.pColorBlendState = &colorBlend,
		.pDynamicState = &dynamicState,
		.layout = pipelineLayout,
		.renderPass = context.render_pass,
		.subpass = 0,
		.basePipelineHandle = VK_NULL_HANDLE
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr,
	                              &unlitBlendPipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan blending pipeline\n";
		return false;
	}

	return true;
}

bool createPipelines() {
	const auto vertexCode = readFile("shaders/scene.vert.spv");
	const auto fragmentCode = readFile("shaders/scene.frag.spv");

	const VkShaderModule vertexModule = createShaderModule(vertexCode);
	const VkShaderModule fragmentModule = createShaderModule(fragmentCode);

	const bool sceneOk = createGraphicsPipeline(vertexModule, fragmentModule, scenePipeline);

	vkDestroyShaderModule(context.device, vertexModule, nullptr);
	vkDestroyShaderModule(context.device, fragmentModule, nullptr);

	if (!sceneOk) {
		return false;
	}

	const auto pictureVertexCode = readFile("shaders/picture.vert.spv");
	const auto pictureFragmentCode = readFile("shaders/picture.frag.spv");

	const VkShaderModule pictureVertexModule = createShaderModule(pictureVertexCode);
	const VkShaderModule pictureFragmentModule = createShaderModule(pictureFragmentCode);

	const bool pictureOk = createGraphicsPipeline(pictureVertexModule, pictureFragmentModule,
	                                              picturePipeline);

	vkDestroyShaderModule(context.device, pictureVertexModule, nullptr);
	vkDestroyShaderModule(context.device, pictureFragmentModule, nullptr);

	if (!pictureOk) {
		return false;
	}

	const auto unlitVertexCode = readFile("shaders/unlit.vert.spv");
	const auto unlitFragmentCode = readFile("shaders/unlit.frag.spv");

	const VkShaderModule unlitVertexModule = createShaderModule(unlitVertexCode);
	const VkShaderModule unlitFragmentModule = createShaderModule(unlitFragmentCode);

	const bool unlitOk = createGraphicsPipeline(unlitVertexModule, unlitFragmentModule,
	                                            unlitPipeline);
	const bool unlitBlendOk = createBlendPipeline(unlitVertexModule, unlitFragmentModule);

	vkDestroyShaderModule(context.device, unlitVertexModule, nullptr);
	vkDestroyShaderModule(context.device, unlitFragmentModule, nullptr);

	return unlitOk && unlitBlendOk;
}

// Раскладка конвейера карты теней: те же наборы сцены и модели, что у
// основного конвейера, но без push-констант.
bool createShadowPipelineLayout() {
	const VkDescriptorSetLayout layouts[] = { sceneSetLayout, modelSetLayout };

	const VkPipelineLayoutCreateInfo layoutInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = static_cast<uint32_t>(std::size(layouts)),
		.pSetLayouts = layouts
	};

	if (vkCreatePipelineLayout(context.device, &layoutInfo, nullptr,
	                           &shadowPipelineLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline layout\n";
		return false;
	}

	return true;
}

// Конвейер прохода карты теней: единственный вершинный шейдер, который
// проецирует геометрию матрицей солнца. Цветовых вложений нет, поэтому
// pColorBlendState отсутствует, а формат вложения глубины задаётся через
// VkPipelineRenderingCreateInfo — конвейер создаётся для динамического
// рендеринга, без VkRenderPass.
bool createShadowPipeline() {
	const auto vertexCode = readFile("shaders/shadow.vert.spv");
	const VkShaderModule vertexModule = createShaderModule(vertexCode);

	if (vertexModule == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo stage{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vertexModule,
		.pName = "main"
	};

	const VkPipelineVertexInputStateCreateInfo vertexInput{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertexBindingDescription,
		.vertexAttributeDescriptionCount =
			static_cast<uint32_t>(std::size(vertexAttributeDescriptions)),
		.pVertexAttributeDescriptions = vertexAttributeDescriptions
	};

	const VkPipelineInputAssemblyStateCreateInfo inputAssembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE
	};

	const VkPipelineViewportStateCreateInfo viewportState{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1
	};

	// Сдвиг глубины включается динамически: его величина задаётся перед
	// проходом карты теней и настраивается из интерфейса.
	const VkPipelineRasterizationStateCreateInfo rasterization{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		// Задние грани отсекаются: в карту глубины попадают только
		// поверхности, обращённые к солнцу.
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f
	};

	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE
	};

	const VkPipelineDepthStencilStateCreateInfo depthStencil{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS
	};

	const std::vector<VkDynamicState> dynamicStates = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_DEPTH_BIAS
	};

	const VkPipelineDynamicStateCreateInfo dynamicState{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
		.pDynamicStates = dynamicStates.data()
	};

	// Динамический рендеринг: формат вложения глубины задаётся здесь, а не
	// в VkRenderPass. Цветовых вложений нет.
	const VkPipelineRenderingCreateInfo renderingInfo{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.colorAttachmentCount = 0,
		.pColorAttachmentFormats = nullptr,
		.depthAttachmentFormat = context.shadow_format
	};

	const VkGraphicsPipelineCreateInfo pipelineInfo{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &renderingInfo,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertexInput,
		.pInputAssemblyState = &inputAssembly,
		.pViewportState = &viewportState,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depthStencil,
		.pColorBlendState = nullptr,
		.pDynamicState = &dynamicState,
		.layout = shadowPipelineLayout,
		.renderPass = VK_NULL_HANDLE,
		.subpass = 0,
		.basePipelineHandle = VK_NULL_HANDLE
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipelineInfo, nullptr, &shadowPipeline);

	vkDestroyShaderModule(context.device, vertexModule, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create shadow graphics pipeline\n";
		return false;
	}

	return true;
}

// ---------------------------------------------------------------------------
// Данные источников света
// ---------------------------------------------------------------------------

// Пересоздание storage-буфера, если выросло число источников. Буфер
// освобождается и создаётся заново, а дескриптор обновляется.
bool ensureStorageCapacity(HostBuffer& buffer, uint32_t binding, VkDeviceSize required) {
	if (buffer.buffer != VK_NULL_HANDLE && buffer.capacity >= required) {
		return true;
	}

	const VkDeviceSize newSize = std::max(required, buffer.capacity * 2);

	destroyHostBuffer(buffer);

	if (!createHostBuffer(newSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr, buffer)) {
		return false;
	}

	writeStorageDescriptor(binding, buffer);

	return true;
}

// ---------------------------------------------------------------------------
// Список отрисовки
// ---------------------------------------------------------------------------

struct DrawItem {
	const Mesh* mesh = nullptr;
	glm::mat4 model = glm::mat4(1.0f);
	glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f};
	glm::vec4 specular{0.5f, 0.5f, 0.5f, 32.0f};
	// Материал: набор дескрипторов с текстурой альбедо. nullptr — объект
	// рисуется без текстуры (фигуры визуализации источников).
	const TexturedMaterial* material = nullptr;
	// Слот в общем uniform-буфере моделей. Назначается до записи команд,
	// потому что свойства моделей нужны и проходу карты теней, и основному.
	uint32_t slot = 0;
};

// Освещённые объекты рисуются пайплайном сцены, картина — пайплайном с
// push-константами анаглифа, поэтому списки разделяются.
std::vector<DrawItem> litItems;
std::vector<DrawItem> pictureItems;
std::vector<DrawItem> unlitItems;
std::vector<DrawItem> transparentItems;

} // namespace

// ---------------------------------------------------------------------------
// Публичный интерфейс приложения
// ---------------------------------------------------------------------------

namespace application {

namespace {

GLFWwindow* window = nullptr;

bool mouseButtonHeld = false;
double lastMouseX = 0.0;
double lastMouseY = 0.0;

// При 90° ось поворота совпадает с направлением взгляда.
constexpr float maxPitchDegrees = 89.0f;
constexpr double mouseSensitivity = 0.3;
constexpr float cameraMoveSpeed = 5.0f;

} // namespace

// Запоминаем окно и подписываемся на события мыши и колеса.
void attachWindow(GLFWwindow* const glfwWindow) {
	window = glfwWindow;

	glfwSetMouseButtonCallback(window, [](GLFWwindow*, int button, int action, int) {
		application::onMouseButton(button, action);
	});

	glfwSetCursorPosCallback(window, [](GLFWwindow*, double xpos, double ypos) {
		application::onCursorPos(xpos, ypos);
	});

	glfwSetScrollCallback(window, [](GLFWwindow*, double, double yoffset) {
		application::onScroll(yoffset);
	});
}

// Вращение камеры по зажатой левой кнопке мыши.
void onMouseButton(int button, int action) {
	if (button != GLFW_MOUSE_BUTTON_LEFT) {
		return;
	}

	mouseButtonHeld = (action == GLFW_PRESS);

	if (mouseButtonHeld && window != nullptr) {
		glfwGetCursorPos(window, &lastMouseX, &lastMouseY);
	}
}

// Перетаскивание курсора поворачивает камеру. Пока курсор над интерфейсом
// ImGui, поворот не выполняется, но позиция запоминается.
void onCursorPos(double xpos, double ypos) {
	if (!mouseButtonHeld) {
		return;
	}

	if (ImGui::GetIO().WantCaptureMouse) {
		lastMouseX = xpos;
		lastMouseY = ypos;
		return;
	}

	const double dx = xpos - lastMouseX;
	const double dy = ypos - lastMouseY;

	lastMouseX = xpos;
	lastMouseY = ypos;

	camera.yawDegrees += static_cast<float>(dx * mouseSensitivity);
	camera.pitchDegrees = glm::clamp(
		camera.pitchDegrees - static_cast<float>(dy * mouseSensitivity),
		-maxPitchDegrees, maxPitchDegrees
	);
}

// Колесо мыши меняет угол обзора камеры.
void onScroll(double yoffset) {
	if (ImGui::GetIO().WantCaptureMouse) {
		return;
	}

	camera.fovDegrees = glm::clamp(
		camera.fovDegrees - static_cast<float>(yoffset) * 3.0f, 15.0f, 90.0f
	);
}

// Загрузка всех текстур из папки и создание наборов дескрипторов
// материалов. Имена файлов без расширения становятся именами материалов
// в выпадающем списке интерфейса.
bool createTexturesAndMaterials() {
	namespace fs = std::filesystem;

	if (!fs::exists(texturesDirectory)) {
		std::cerr << "Textures directory not found: " << texturesDirectory << '\n';
		return false;
	}

	std::vector<std::string> files;

	for (const fs::directory_entry& entry : fs::directory_iterator(texturesDirectory)) {
		if (!entry.is_regular_file()) {
			continue;
		}

		const std::string extension = entry.path().extension().string();

		std::string lower;
		for (char c : extension) {
			lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		}

		if (lower == ".png" || lower == ".jpg" || lower == ".jpeg" || lower == ".bmp" ||
		    lower == ".tga" || lower == ".gif") {
			files.push_back(entry.path().string());
		}
	}

	std::sort(files.begin(), files.end());

	if (files.empty()) {
		std::cerr << "No texture files found in " << texturesDirectory << '\n';
		return false;
	}

	textures.reserve(files.size());
	materials.reserve(files.size());

	for (const std::string& path : files) {
		Texture texture;
		if (!createTextureFromFile(path, texture)) {
			return false;
		}

		textures.push_back(std::move(texture));

		TexturedMaterial material;
		material.name = fs::path(path).stem().string();

		if (!createMaterialDescriptorSet(textures.back(), material.descriptorSet)) {
			return false;
		}

		materials.push_back(std::move(material));

		std::cout << "Loaded texture: " << path << '\n';
	}

	// Резервный набор дескрипторов: та же раскладка, что у материалов, но
	// с первой текстурой. Используется фигурами визуализации источников,
	// которые рисуются без текстур.
	if (!createMaterialDescriptorSet(textures.front(), fallbackMaterialSet)) {
		return false;
	}

	return true;
}

bool initialize() {
	// При любой ошибке освобождаем уже созданные ресурсы: иначе их уничтожит
	// освобождение аллокатора, что приводит к assertion в VMA.
	auto fail = []() {
		shutdown();
		return false;
	};

	// Одноразовый command pool для копирования в VRAM.
	const VkCommandPoolCreateInfo transferPoolInfo{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = 0,
		.queueFamilyIndex = context.graphics_queue_index
	};

	if (vkCreateCommandPool(context.device, &transferPoolInfo, nullptr,
	                        &transferCommandPool) != VK_SUCCESS) {
		std::cerr << "Failed to create transfer command pool\n";
		return fail();
	}

	// Геометрия сцены.
	if (!createMesh(pyramidMesh, makePyramid(0.5f, 1.0f))) {
		return fail();
	}

	if (!createMesh(floorMesh, makeFloor(floorHalfSize, 12.0f))) {
		return fail();
	}

	if (!createMesh(wallMesh, makeWall(floorHalfSize, 6.0f, 6.0f, 2.0f))) {
		return fail();
	}

	if (!createMesh(pictureMesh, makePicture(2.6f, 3.2f))) {
		return fail();
	}

	if (!createMesh(cubeMesh, makeCube())) {
		return fail();
	}

	if (!createMesh(coneMesh, makeCone(24))) {
		return fail();
	}

	if (!createDescriptorLayouts()) {
		return fail();
	}

	if (!createDescriptorPoolAndSets()) {
		return fail();
	}

	if (!createDescriptorData()) {
		return fail();
	}

	// Текстуры и материалы: наборы дескрипторов ссылаются на общий
	// uniform-буфер моделей, поэтому создаются после него.
	if (!createTexturesAndMaterials()) {
		return fail();
	}

	if (!createPipelineLayout()) {
		return fail();
	}

	if (!createPipelines()) {
		return fail();
	}

	if (!createShadowPipelineLayout()) {
		return fail();
	}

	if (!createShadowPipeline()) {
		return fail();
	}

	// Стартовый выбор текстур: пирамида — pool, пол — chess, стена — bricks.
	const auto findMaterial = [](const char* name) -> int {
		for (size_t i = 0; i < materials.size(); ++i) {
			if (materials[i].name == name) {
				return static_cast<int>(i);
			}
		}

		return 0;
	};

	state.pyramidTextureIndex = findMaterial("pool");
	state.floorTextureIndex = findMaterial("chess");
	state.wallTextureIndex = findMaterial("bricks");
	state.pictureTextureIndex = findMaterial("chess");

	// Стартовый набор источников света. Интенсивности подобраны так, чтобы
	// вклад направленного источника (и его тень) читался на фоне остальных.
	PointLight warmPoint;
	warmPoint.position = glm::vec3{ 2.6f, 2.4f, 2.2f };
	warmPoint.color = glm::vec3{ 1.0f, 0.78f, 0.45f };
	warmPoint.intensity = 5.0f;
	warmPoint.range = 12.0f;
	pointLights.push_back(warmPoint);

	// Подсветка картины: источник перед стеной, чтобы анаглиф читался.
	PointLight pictureLight;
	pictureLight.position = glm::vec3{ 0.0f, 3.0f, -floorHalfSize + 4.0f };
	pictureLight.color = glm::vec3{ 1.0f, 0.97f, 0.92f };
	pictureLight.intensity = 3.0f;
	pictureLight.range = 10.0f;
	pointLights.push_back(pictureLight);

	SpotLight overheadSpot;
	overheadSpot.position = glm::vec3{ -2.0f, 5.0f, -1.0f };
	overheadSpot.color = glm::vec3{ 0.7f, 0.82f, 1.0f };
	overheadSpot.intensity = 22.0f;
	overheadSpot.range = 18.0f;
	overheadSpot.yawDegrees = 25.0f;
	overheadSpot.pitchDegrees = -70.0f;
	overheadSpot.outerAngleDegrees = 34.0f;
	overheadSpot.innerAngleDegrees = 15.0f;
	spotLights.push_back(overheadSpot);

	return true;
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, scenePipeline, nullptr);
	vkDestroyPipeline(context.device, picturePipeline, nullptr);
	vkDestroyPipeline(context.device, unlitPipeline, nullptr);
	vkDestroyPipeline(context.device, unlitBlendPipeline, nullptr);
	vkDestroyPipeline(context.device, shadowPipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
	vkDestroyPipelineLayout(context.device, shadowPipelineLayout, nullptr);

	destroyHostBuffer(pointLightBuffer);
	destroyHostBuffer(spotLightBuffer);
	destroyHostBuffer(modelUniformBuffer);
	destroyHostBuffer(sceneUniformBuffer);

	destroyDeviceBuffer(pyramidMesh.buffer);
	destroyDeviceBuffer(floorMesh.buffer);
	destroyDeviceBuffer(wallMesh.buffer);
	destroyDeviceBuffer(pictureMesh.buffer);
	destroyDeviceBuffer(cubeMesh.buffer);
	destroyDeviceBuffer(coneMesh.buffer);

	for (Texture& texture : textures) {
		destroyTexture(texture);
	}
	textures.clear();
	materials.clear();
	fallbackMaterialSet = VK_NULL_HANDLE;

	if (transferCommandPool != VK_NULL_HANDLE) {
		vkDestroyCommandPool(context.device, transferCommandPool, nullptr);
		transferCommandPool = VK_NULL_HANDLE;
	}

	if (descriptorPool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
		descriptorPool = VK_NULL_HANDLE;
	}

	if (sceneSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, sceneSetLayout, nullptr);
		sceneSetLayout = VK_NULL_HANDLE;
	}

	if (modelSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, modelSetLayout, nullptr);
		modelSetLayout = VK_NULL_HANDLE;
	}
}

// ---------------------------------------------------------------------------
// Интерфейс
// ---------------------------------------------------------------------------

namespace {

void drawCameraPanel() {
	ImGui::Begin("Камера");

	ImGui::DragFloat3("Позиция", &camera.position.x, 0.05f);
	ImGui::DragFloat("Азимут", &camera.yawDegrees, 0.5f, -360.0f, 360.0f, "%.0f grad");
	ImGui::DragFloat("Тангаж", &camera.pitchDegrees, 0.5f, -maxPitchDegrees, maxPitchDegrees,
	                 "%.0f grad");
	ImGui::DragFloat("Угол обзора", &camera.fovDegrees, 0.5f, 15.0f, 90.0f, "%.0f grad");

	ImGui::Separator();
	ImGui::TextUnformatted("ЛКМ + движение мыши — поворот камеры");
	ImGui::TextUnformatted("Колесо мыши — угол обзора");
	ImGui::TextUnformatted("W / A / S / D — перемещение, Q / E — вверх и вниз");

	ImGui::End();
}

void drawMaterialControls(const char* id, Material& material) {
	ImGui::PushID(id);

	ImGui::ColorEdit3("Альбедо", &material.albedo.x);
	ImGui::ColorEdit3("Цвет блика", &material.specularColor.x);
	ImGui::DragFloat("Коэффициент блика", &material.shininess, 1.0f, 1.0f, 256.0f, "%.0f");

	ImGui::PopID();
}

// Выпадающий список выбора текстуры материала.
void drawTextureSelector(const char* label, int& textureIndex) {
	std::vector<const char*> names;
	names.reserve(materials.size());

	for (const TexturedMaterial& material : materials) {
		names.push_back(material.name.c_str());
	}

	ImGui::Combo(label, &textureIndex, names.data(), static_cast<int>(names.size()));
}

void drawScenePanel() {
	ImGui::Begin("Сцена");

	ImGui::TextUnformatted("Рассеянный свет (ambient)");
	ImGui::ColorEdit3("Цвет ambient", &state.ambientColor.x);
	ImGui::DragFloat("Сила ambient", &state.ambientIntensity, 0.01f, 0.0f, 5.0f, "%.2f");

	ImGui::Separator();
	ImGui::TextUnformatted("Направленный источник");
	ImGui::ColorEdit3("Цвет направленного", &state.directionalColor.x);
	ImGui::DragFloat("Интенсивность направленного", &state.directionalIntensity, 0.01f, 0.0f,
	                 10.0f, "%.2f");
	ImGui::DragFloat("Азимут к источнику", &state.directionalYawDegrees, 0.5f, -360.0f, 360.0f,
	                 "%.0f grad");
	ImGui::DragFloat("Тангаж к источнику", &state.directionalPitchDegrees, 0.5f, -89.0f, 89.0f,
	                 "%.0f grad");

	ImGui::Separator();
	ImGui::TextUnformatted("Карта теней");
	ImGui::Checkbox("Включить тени", &state.shadowsEnabled);
	ImGui::DragFloat("Площадь проекции", &state.shadowAreaHalfSize, 0.1f, 1.0f, 40.0f,
	                 "%.1f");
	ImGui::DragFloat("Сдвиг глубины", &state.shadowDepthBias, 0.0001f, 0.0f, 0.05f, "%.4f");
	ImGui::DragFloat("Сдвиг растеризатора", &state.shadowRasterBias, 0.05f, 0.0f, 10.0f,
	                 "%.2f");
	ImGui::DragFloat("Наклонный сдвиг", &state.shadowRasterSlopeBias, 0.05f, 0.0f, 10.0f,
	                 "%.2f");

	ImGui::Separator();
	ImGui::TextUnformatted("Материал пирамиды");
	drawTextureSelector("Текстура", state.pyramidTextureIndex);
	drawMaterialControls("pyramid", state.pyramidMaterial);

	ImGui::Separator();
	ImGui::TextUnformatted("Материал пола");
	drawTextureSelector("Текстура##floor", state.floorTextureIndex);
	drawMaterialControls("floor", state.floorMaterial);

	ImGui::Separator();
	ImGui::TextUnformatted("Материал стены");
	drawTextureSelector("Текстура##wall", state.wallTextureIndex);
	drawMaterialControls("wall", state.wallMaterial);

	ImGui::Separator();
	ImGui::TextUnformatted("Картина");
	drawTextureSelector("Текстура##picture", state.pictureTextureIndex);
	ImGui::Checkbox("Анаглифное сэмплирование", &state.pictureAnaglyphEnabled);
	ImGui::DragFloat("Сила эффекта", &state.anaglyphStrength, 0.001f, 0.0f, 0.2f, "%.3f");
	ImGui::DragFloat("Пульсация", &state.anaglyphPulse, 0.01f, 0.0f, 3.0f, "%.2f");
	drawMaterialControls("picture", state.pictureMaterial);

	ImGui::Separator();
	ImGui::TextUnformatted("Объект");
	ImGui::DragFloat3("Позиция объекта", &state.objectPosition.x, 0.05f);
	ImGui::DragFloat3("Поворот объекта", &state.objectRotationDegrees.x, 0.5f, -360.0f, 360.0f);
	ImGui::DragFloat3("Масштаб объекта", &state.objectScale.x, 0.05f, 0.1f, 5.0f);

	ImGui::Separator();
	ImGui::TextUnformatted("Анимация");
	if (ImGui::Button(state.animationPaused ? "Продолжить" : "Пауза")) {
		state.animationPaused = !state.animationPaused;
	}
	ImGui::SameLine();
	if (ImGui::Button("Сброс анимации")) {
		state.animationTime = 0.0f;
		state.animationPaused = false;
	}

	// Перемотка таймлайна останавливает анимацию, иначе значение ползунка
	// тут же сдвинулось бы на следующий кадр.
	if (ImGui::SliderFloat("Таймлайн", &state.animationTime, 0.0f, cycleDuration(), "%.2f s")) {
		state.animationPaused = true;
	}

	ImGui::SliderFloat("Скорость", &state.animationSpeed, 0.1f, 5.0f, "%.2fx");
	ImGui::SliderFloat("Радиус спирали", &state.orbitRadius, 0.2f, maxOrbitRadius, "%.2f");
	ImGui::SliderFloat("Плотность витков", &state.spiralTurns, minSpiralTurns, 6.0f, "%.1f");

	ImGui::End();
}

void drawLightPanels() {
	ImGui::Begin("Источники света");

	ImGui::Checkbox("Показывать визуализацию источников", &state.showLightVisualization);

	ImGui::Separator();
	ImGui::TextUnformatted("Точечные источники");

	int removePointLight = -1;

	for (size_t i = 0; i < pointLights.size(); ++i) {
		PointLight& light = pointLights[i];

		ImGui::PushID(static_cast<int>(i));

		const std::string header = "Точечный #" + std::to_string(i);
		if (ImGui::CollapsingHeader(header.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::Checkbox("Включён", &light.enabled);
			ImGui::DragFloat3("Позиция", &light.position.x, 0.05f);
			ImGui::ColorEdit3("Цвет", &light.color.x);
			ImGui::DragFloat("Интенсивность", &light.intensity, 0.1f, 0.0f, 200.0f, "%.1f");
			ImGui::DragFloat("Радиус действия", &light.range, 0.1f, 0.5f, 60.0f, "%.1f");
			ImGui::Checkbox("Прикрепить к пирамиде", &light.attachedToObject);

			if (ImGui::Button("Удалить")) {
				removePointLight = static_cast<int>(i);
			}
		}

		ImGui::PopID();
	}

	if (ImGui::Button("Добавить точечный источник")) {
		PointLight light;
		light.position = glm::vec3{ 0.0f, 2.0f, 0.0f };
		light.color = glm::vec3{ 0.6f, 0.85f, 1.0f };
		light.intensity = 15.0f;
		light.range = 10.0f;
		pointLights.push_back(light);
	}

	if (removePointLight >= 0) {
		pointLights.erase(pointLights.begin() + removePointLight);
	}

	ImGui::Separator();
	ImGui::TextUnformatted("Прожекторные источники");

	int removeSpotLight = -1;

	for (size_t i = 0; i < spotLights.size(); ++i) {
		SpotLight& light = spotLights[i];

		ImGui::PushID(1000 + static_cast<int>(i));

		const std::string header = "Прожекторный #" + std::to_string(i);
		if (ImGui::CollapsingHeader(header.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
			ImGui::Checkbox("Включён", &light.enabled);
			ImGui::DragFloat3("Позиция", &light.position.x, 0.05f);
			ImGui::ColorEdit3("Цвет", &light.color.x);
			ImGui::DragFloat("Интенсивность", &light.intensity, 0.5f, 0.0f, 500.0f, "%.1f");
			ImGui::DragFloat("Радиус действия", &light.range, 0.1f, 1.0f, 60.0f, "%.1f");
			ImGui::DragFloat("Азимут", &light.yawDegrees, 0.5f, -360.0f, 360.0f, "%.0f grad");
			ImGui::DragFloat("Тангаж", &light.pitchDegrees, 0.5f, -89.0f, 89.0f, "%.0f grad");
			ImGui::DragFloat("Внешний угол", &light.outerAngleDegrees, 0.5f, 1.0f, 89.0f,
			                 "%.0f grad");
			ImGui::DragFloat("Внутренний угол", &light.innerAngleDegrees, 0.5f, 0.5f, 89.0f,
			                 "%.0f grad");
			ImGui::Checkbox("Прикрепить к пирамиде", &light.attachedToObject);

			// Мягкий край возможен, только если внешний угол шире внутреннего.
			if (light.innerAngleDegrees > light.outerAngleDegrees) {
				light.innerAngleDegrees = light.outerAngleDegrees;
			}

			if (ImGui::Button("Удалить")) {
				removeSpotLight = static_cast<int>(i);
			}
		}

		ImGui::PopID();
	}

	if (ImGui::Button("Добавить прожекторный источник")) {
		SpotLight light;
		light.position = glm::vec3{ 0.0f, 4.0f, 0.0f };
		light.color = glm::vec3{ 1.0f, 1.0f, 1.0f };
		light.intensity = 60.0f;
		light.range = 15.0f;
		light.pitchDegrees = -70.0f;
		light.outerAngleDegrees = 30.0f;
		light.innerAngleDegrees = 12.0f;
		spotLights.push_back(light);
	}

	if (removeSpotLight >= 0) {
		spotLights.erase(spotLights.begin() + removeSpotLight);
	}

	ImGui::End();
}

// Перемещение камеры клавишами WASD.
void updateCameraMovement(double deltaTime) {
	if (window == nullptr || ImGui::GetIO().WantCaptureKeyboard) {
		return;
	}

	const float speed = cameraMoveSpeed * static_cast<float>(deltaTime);

	const float yaw = glm::radians(camera.yawDegrees);
	const float pitch = glm::radians(camera.pitchDegrees);

	const glm::vec3 forward{ std::sin(yaw) * std::cos(pitch), std::sin(pitch),
		                     -std::cos(yaw) * std::cos(pitch) };
	const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));

	glm::vec3 offset(0.0f);

	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) {
		offset += forward;
	}
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) {
		offset -= forward;
	}
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) {
		offset += right;
	}
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) {
		offset -= right;
	}
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
		offset.y -= 1.0f;
	}
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) {
		offset.y += 1.0f;
	}

	if (glm::dot(offset, offset) > 0.0f) {
		camera.position += glm::normalize(offset) * speed;
	}
}

} // namespace

void update(double time) {
	static double previousUpdateTime = 0.0;
	static bool hasPreviousUpdateTime = false;

	if (!hasPreviousUpdateTime) {
		hasPreviousUpdateTime = true;
		previousUpdateTime = time;
	}

	const double deltaTime = time - previousUpdateTime;
	previousUpdateTime = time;

	if (!state.animationPaused) {
		state.animationTime += static_cast<float>(deltaTime);
	}

	// После смены скорости длительность цикла меняется, и время может
	// выйти за её новые границы.
	const float duration = cycleDuration();
	state.animationTime -= std::floor(state.animationTime / duration) * duration;
	state.animationTime = std::clamp(state.animationTime, 0.0f, duration);

	updateCameraMovement(deltaTime);

	drawCameraPanel();
	drawScenePanel();
	drawLightPanels();
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	// Матрицы вида и проекции.
	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	const float yaw = glm::radians(camera.yawDegrees);
	const float pitch = glm::radians(camera.pitchDegrees);

	const glm::vec3 forward{ std::sin(yaw) * std::cos(pitch), std::sin(pitch),
		                     -std::cos(yaw) * std::cos(pitch) };
	const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
	const glm::vec3 up = glm::cross(right, forward);

	const glm::mat4 view = glm::lookAt(camera.position, camera.position + forward, up);

	glm::mat4 projection = glm::perspective(
		glm::radians(camera.fovDegrees), aspect, 0.1f, 120.0f
	);

	// В Vulkan ось Y в NDC направлена вниз, поэтому изображение отражается.
	// Отражение выполняется в проекции, а не в матрице вида: у проекции в
	// строке Y всего одно ненулевое значение, поэтому знак меняется у всей
	// строки разом. Отражение одного элемента матрицы вида (как это было в
	// лабораторной №1) при наклонной камере искажает базис вида и ломает
	// winding у части граней: они отсекаются поодиночке.
	projection[1][1] *= -1.0f;

	const glm::mat4 viewProjection = projection * view;

	// Матрица солнца для карты теней: вид из LookAt, ортографическая проекция.
	const glm::mat4 lightViewProjection = lightViewProjectionMatrix();

	// Трансформация главного объекта нужна и для «прикреплённых» источников.
	const glm::mat4 pyramidModel = pyramidModelMatrix();

	// ---- Сборка данных источников света ----
	std::vector<GpuPointLight> gpuPointLights;
	std::vector<GpuSpotLight> gpuSpotLights;

	gpuPointLights.reserve(pointLights.size());
	gpuSpotLights.reserve(spotLights.size());

	for (const PointLight& light : pointLights) {
		if (!light.enabled) {
			continue;
		}

		const glm::vec3 worldPosition = light.attachedToObject
			? glm::vec3(pyramidModel * glm::vec4(light.position, 1.0f))
			: light.position;

		gpuPointLights.push_back(GpuPointLight{
			.positionRange = glm::vec4(worldPosition, light.range),
			.colorIntensity = glm::vec4(light.color, light.intensity)
		});
	}

	for (const SpotLight& light : spotLights) {
		if (!light.enabled) {
			continue;
		}

		const glm::vec3 worldPosition = light.attachedToObject
			? glm::vec3(pyramidModel * glm::vec4(light.position, 1.0f))
			: light.position;

		// Направление луча: от источника к сцене.
		const glm::vec3 direction = directionFromAngles(light.yawDegrees, light.pitchDegrees);

		gpuSpotLights.push_back(GpuSpotLight{
			.positionRange = glm::vec4(worldPosition, light.range),
			.directionCosOuter = glm::vec4(
				direction, std::cos(glm::radians(light.outerAngleDegrees))
			),
			.colorIntensity = glm::vec4(light.color, light.intensity),
			.innerCos = glm::vec4(std::cos(glm::radians(light.innerAngleDegrees)), 0.0f, 0.0f,
			                      0.0f)
		});
	}

	// Storage-буферы источников света. Если источников стало больше, буфер
	// пересоздаётся, а дескриптор обновляется.
	if (!ensureStorageCapacity(pointLightBuffer, 1,
	                           gpuPointLights.size() * sizeof(GpuPointLight))) {
		return;
	}

	if (!ensureStorageCapacity(spotLightBuffer, 2,
	                           gpuSpotLights.size() * sizeof(GpuSpotLight))) {
		return;
	}

	if (!gpuPointLights.empty()) {
		std::memcpy(pointLightBuffer.mapped, gpuPointLights.data(),
		            gpuPointLights.size() * sizeof(GpuPointLight));
	}

	if (!gpuSpotLights.empty()) {
		std::memcpy(spotLightBuffer.mapped, gpuSpotLights.data(),
		            gpuSpotLights.size() * sizeof(GpuSpotLight));
	}

	// ---- Данные сцены ----
	const GpuSceneBlock sceneBlock{
		.viewProjection = viewProjection,
		.cameraPosition = glm::vec4(camera.position, 1.0f),
		.ambientColor = glm::vec4(state.ambientColor, state.ambientIntensity),
		// Направленный источник: направление задано к источнику.
		.directionalDirection = glm::vec4(
			directionFromAngles(state.directionalYawDegrees, state.directionalPitchDegrees),
			state.directionalIntensity
		),
		.directionalColor = glm::vec4(state.directionalColor, 1.0f),
		.lightCounts = glm::vec4(
			static_cast<float>(gpuPointLights.size()),
			static_cast<float>(gpuSpotLights.size()),
			0.0f, 0.0f
		),
		.lightViewProjection = lightViewProjection,
		.shadowParams = glm::vec4(
			1.0f / static_cast<float>(context.shadow_extent.width),
			state.shadowDepthBias,
			0.0f,
			state.shadowsEnabled ? 1.0f : 0.0f
		)
	};

	std::memcpy(sceneUniformBuffer.mapped, &sceneBlock, sizeof(sceneBlock));

	// ---- Список объектов ----
	litItems.clear();
	pictureItems.clear();
	unlitItems.clear();
	transparentItems.clear();

	// Материал по индексу текстуры из выпадающего списка.
	const auto materialByIndex = [](int index) -> const TexturedMaterial* {
		if (materials.empty()) {
			return nullptr;
		}

		const size_t i = std::clamp(static_cast<size_t>(std::max(index, 0)), size_t{ 0 },
		                            materials.size() - 1);
		return &materials[i];
	};

	litItems.push_back(DrawItem{
		.mesh = &pyramidMesh,
		.model = pyramidModel,
		.albedo = glm::vec4(state.pyramidMaterial.albedo, 1.0f),
		.specular = glm::vec4(state.pyramidMaterial.specularColor,
		                      state.pyramidMaterial.shininess),
		.material = materialByIndex(state.pyramidTextureIndex)
	});

	litItems.push_back(DrawItem{
		.mesh = &floorMesh,
		.model = glm::mat4(1.0f),
		.albedo = glm::vec4(state.floorMaterial.albedo, 1.0f),
		.specular = glm::vec4(state.floorMaterial.specularColor,
		                      state.floorMaterial.shininess),
		.material = materialByIndex(state.floorTextureIndex)
	});

	// Стена за сценой: кирпич, на ней висит картина с анаглифом.
	const glm::mat4 wallModel = glm::translate(
		glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -floorHalfSize + 0.01f));

	litItems.push_back(DrawItem{
		.mesh = &wallMesh,
		.model = wallModel,
		.albedo = glm::vec4(state.wallMaterial.albedo, 1.0f),
		.specular = glm::vec4(state.wallMaterial.specularColor,
		                      state.wallMaterial.shininess),
		.material = materialByIndex(state.wallTextureIndex)
	});

	// Картина на стене: рисуется отдельным пайплайном с push-константами
	// анаглифного сэмплирования. Висит по центру стены, чуть выше уровня глаз.
	const glm::mat4 pictureModel = glm::translate(
		glm::mat4(1.0f), glm::vec3(0.0f, 1.6f, -floorHalfSize + 0.03f));

	pictureItems.push_back(DrawItem{
		.mesh = &pictureMesh,
		.model = pictureModel,
		.albedo = glm::vec4(state.pictureMaterial.albedo, 1.0f),
		.specular = glm::vec4(state.pictureMaterial.specularColor,
		                      state.pictureMaterial.shininess),
		.material = materialByIndex(state.pictureTextureIndex)
	});

	// Визуализация источников света: постоянный цвет, без освещения.
	if (state.showLightVisualization) {
		for (const PointLight& light : pointLights) {
			if (!light.enabled) {
				continue;
			}

			const glm::vec3 worldPosition = light.attachedToObject
				? glm::vec3(pyramidModel * glm::vec4(light.position, 1.0f))
				: light.position;

			const glm::mat4 model = glm::translate(glm::mat4(1.0f), worldPosition) *
			                        glm::scale(glm::mat4(1.0f), glm::vec3(0.22f));

			unlitItems.push_back(DrawItem{
				.mesh = &cubeMesh,
				.model = model,
				.albedo = glm::vec4(light.color, 1.0f)
			});
		}

		for (const SpotLight& light : spotLights) {
			if (!light.enabled) {
				continue;
			}

			const glm::vec3 worldPosition = light.attachedToObject
				? glm::vec3(pyramidModel * glm::vec4(light.position, 1.0f))
				: light.position;

			const glm::vec3 direction = directionFromAngles(light.yawDegrees, light.pitchDegrees);

			// Базис, в котором локальная +Z совпадает с направлением луча.
			glm::vec3 side = glm::cross(direction, glm::vec3(0.0f, 1.0f, 0.0f));
			if (glm::dot(side, side) < 1e-8f) {
				side = glm::vec3(1.0f, 0.0f, 0.0f);
			} else {
				side = glm::normalize(side);
			}

			const glm::vec3 sideUp = glm::cross(direction, side);

			const glm::mat4 orientation{
				glm::vec4(side, 0.0f),
				glm::vec4(sideUp, 0.0f),
				glm::vec4(direction, 0.0f),
				glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)
			};

			// Конус показывает направление и угол луча. Он намеренно небольшой:
			// иначе перекрывает сцену.
			const float coneLength = std::clamp(light.range * 0.08f, 0.6f, 1.5f);
			const float coneRadius = coneLength *
			                         std::tan(glm::radians(light.outerAngleDegrees));

			const glm::mat4 model = glm::translate(glm::mat4(1.0f), worldPosition) *
			                        orientation *
			                        glm::scale(glm::mat4(1.0f),
			                                   glm::vec3(coneRadius, coneRadius, coneLength));

			transparentItems.push_back(DrawItem{
				.mesh = &coneMesh,
				.model = model,
				.albedo = glm::vec4(light.color, 0.12f)
			});

			const glm::mat4 lampModel = glm::translate(glm::mat4(1.0f), worldPosition) *
			                            glm::scale(glm::mat4(1.0f), glm::vec3(0.22f));

			unlitItems.push_back(DrawItem{
				.mesh = &cubeMesh,
				.model = lampModel,
				.albedo = glm::vec4(light.color, 1.0f)
			});
		}
	}

	// ---- Запись команд ----
	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin);

	const VkDeviceSize vertexOffset = 0;

	// Счётчик слотов общего буфера моделей: каждому объекту — свой слот.
	// Слоты назначаются до записи команд: свойства моделей нужны и проходу
	// карты теней, и основному проходу.
	uint32_t slot = 0;

	auto assignSlots = [&](std::vector<DrawItem>& items) {
		for (DrawItem& item : items) {
			if (slot >= maxModelSlots) {
				break;
			}

			item.slot = slot++;

			const GpuModelBlock modelBlock{
				.model = item.model,
				.normalMatrix = glm::mat4(
					glm::transpose(glm::inverse(glm::mat3(item.model)))
				),
				.albedo = item.albedo,
				.specular = item.specular
			};

			std::memcpy(static_cast<char*>(modelUniformBuffer.mapped) +
			                static_cast<size_t>(item.slot * modelSlotStride),
			            &modelBlock, sizeof(modelBlock));
		}
	};

	assignSlots(litItems);
	assignSlots(pictureItems);
	assignSlots(unlitItems);
	assignSlots(transparentItems);

	// ---- Проход карты теней ----
	// Геометрия рисуется динамическим рендерингом в изображение глубины
	// с точки зрения солнца. Рисуются только освещённые объекты: фигуры
	// визуализации источников света теней не отбрасывают.
	if (state.shadowsEnabled) {
		graphics::internal::beginShadowPass(fd.command_buffer);

		const VkViewport shadowViewport{
			0.0f, 0.0f,
			float(context.shadow_extent.width), float(context.shadow_extent.height),
			0.0f, 1.0f
		};
		const VkRect2D shadowScissor{ .offset = { 0, 0 }, .extent = context.shadow_extent };

		vkCmdSetViewport(fd.command_buffer, 0, 1, &shadowViewport);
		vkCmdSetScissor(fd.command_buffer, 0, 1, &shadowScissor);

		// Сдвиг глубины растеризатора: постоянная и наклонная составляющие.
		// Сдвиг отодвигает записанную глубину от источника, чтобы
		// поверхность не затеняла сама себя.
		vkCmdSetDepthBias(fd.command_buffer, state.shadowRasterBias, 0.0f,
		                  state.shadowRasterSlopeBias);

		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);

		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        shadowPipelineLayout, 0, 1, &sceneDescriptorSet, 0, nullptr);

		auto drawShadowItems = [&](const std::vector<DrawItem>& items) {
			for (const DrawItem& item : items) {
				const uint32_t dynamicOffset = static_cast<uint32_t>(item.slot * modelSlotStride);

				const VkDescriptorSet* set = item.material != nullptr
				                             ? &item.material->descriptorSet
				                             : &fallbackMaterialSet;

				vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
				                        shadowPipelineLayout, 1, 1, set, 1, &dynamicOffset);

				vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &item.mesh->buffer.buffer,
				                       &vertexOffset);
				vkCmdDraw(fd.command_buffer, item.mesh->vertexCount, 1, 0, 0);
			}
		};

		drawShadowItems(litItems);
		drawShadowItems(pictureItems);

		graphics::internal::endShadowPass(fd.command_buffer);
	}

	// ---- Основной проход ----
	const VkClearValue clears[2] = {
		{ .color = { { 0.04f, 0.05f, 0.07f, 1.0f } } },
		{ .depthStencil = { .depth = 1.0f, .stencil = 0 } },
	};

	const VkRenderPassBeginInfo renderPassBegin{
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clears
	};
	vkCmdBeginRenderPass(fd.command_buffer, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport{
		0.0f, 0.0f,
		float(context.swapchain_extent.width), float(context.swapchain_extent.height),
		0.0f, 1.0f
	};
	const VkRect2D scissor{ .offset = { 0, 0 }, .extent = context.swapchain_extent };

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	// Набор дескрипторов сцены общий для всех объектов.
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
	                         0, 1, &sceneDescriptorSet, 0, nullptr);

	// Push-константы анаглифного эффекта картины: включение, время, сила и
	// пульсация смещения глаз. Свойства моделей остаются в uniform-буфере.
	const GpuEffectPush effectPush{
		.anaglyph = glm::vec4(
			state.pictureAnaglyphEnabled ? 1.0f : 0.0f,
			state.animationTime,
			state.anaglyphStrength,
			state.anaglyphPulse
		)
	};

	auto drawItems = [&](const std::vector<DrawItem>& items, VkPipeline pipeline,
	                     bool pushEffect) {
		if (items.empty()) {
			return;
		}

		vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

		if (pushEffect) {
			vkCmdPushConstants(fd.command_buffer, pipelineLayout,
			                   VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GpuEffectPush),
			                   &effectPush);
		}

		for (const DrawItem& item : items) {
			// Смещение в динамическом дескрипторе измеряется в байтах и должно
			// быть кратно минимальному выравниванию uniform-буфера.
			const uint32_t dynamicOffset = static_cast<uint32_t>(item.slot * modelSlotStride);

			// У каждого материала свой набор дескрипторов: динамический
			// uniform-буфер свойств и кортеж изображение-сэмплер. Смещение
			// задаётся прямо в команде привязки набора к пайплайну.
			const VkDescriptorSet* set = item.material != nullptr
			                             ? &item.material->descriptorSet
			                             : &fallbackMaterialSet;

			vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
			                         pipelineLayout, 1, 1, set, 1, &dynamicOffset);

			vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &item.mesh->buffer.buffer,
			                       &vertexOffset);
			vkCmdDraw(fd.command_buffer, item.mesh->vertexCount, 1, 0, 0);
		}
	};

	drawItems(litItems, scenePipeline, false);
	drawItems(pictureItems, picturePipeline, true);
	drawItems(unlitItems, unlitPipeline, false);
	drawItems(transparentItems, unlitBlendPipeline, false);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
