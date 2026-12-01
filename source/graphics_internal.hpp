#pragma once

#include <cstdint>

#include <vulkan/vulkan_core.h>

#include <vk_mem_alloc.h>

struct GLFWwindow;

namespace graphics::internal {

struct Context {
	VkPhysicalDevice physical_device;
	VkDevice device;

	VmaAllocator allocator;

	VkQueue graphics_queue;
	uint32_t graphics_queue_index;

	VkFormat swapchain_format;
	VkExtent2D swapchain_extent;

	VkRenderPass render_pass;

	// Карта теней: изображение глубины с точки зрения солнца. Каждый кадр
	// заполняется динамическим рендерингом и сэмплируется основным
	// конвейером через сэмплер сравнения.
	VkImage shadow_image;
	VmaAllocation shadow_allocation;
	VkImageView shadow_image_view;
	VkSampler shadow_sampler;
	VkFormat shadow_format;
	VkExtent2D shadow_extent;
};

struct FrameData {
	VkFramebuffer framebuffer;
	VkCommandBuffer command_buffer;
};

extern Context context;

bool initialize(GLFWwindow* const window);
void shutdown();

void resize(uint32_t width, uint32_t height);

FrameData prepare();
void submitAndPresent();

// Начало и конец прохода карты теней. Геометрия рисуется динамическим
// рендерингом (без VkRenderPass и VkFramebuffer) в изображение глубины
// context.shadow_image. Между вызовами приложение задаёт viewport, scissor,
// сдвиг глубины и команды рисования.
void beginShadowPass(VkCommandBuffer command_buffer);
void endShadowPass(VkCommandBuffer command_buffer);

} // namespace graphics::internal