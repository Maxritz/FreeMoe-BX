/**
 * @file vulkan_compute.hpp
 * @brief Compute-shader pipeline: load SPIR-V, bind 3 SSBOs, dispatch, wait.
 *
 * Fixed binding contract shared by all FreeMoe compute kernels (the identity
 * fp32 GEMV first; the Q8 expert-FFN kernels keep the same shape):
 *   set 0 binding 0 = in-x    (input vector SSBO)
 *   set 0 binding 1 = in-w    (matrix SSBO)
 *   set 0 binding 2 = out-y   (output SSBO)
 * plus a u32 push-constant block.
 *
 * Dispatches one command buffer per call (reset -> begin -> pipeline -> set ->
 * push constants -> dispatch -> end -> submit -> fence wait). Descriptor set
 * rebinding per Dispatch via vkUpdateDescriptorSets; command pool is reset
 * per dispatch so repeated dispatches never leak buffers.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <vulkan/vulkan.h>

namespace moefs { namespace gpu {

class VulkanComputePipeline {
public:
    /// Load SPIR-V and create module/pipeline/descriptors.
    /// push_constant_words must be 1..32 (Vulkan guarantees at least 128 B
    /// of push constants on desktop; 32 u32 words is the safe cap).
    bool Load(VkDevice device, uint32_t queue_family, VkQueue queue,
              const uint8_t* spirv, size_t spirv_bytes, uint32_t push_constant_words);
    void Shutdown();

    struct Bindings {
        VkBuffer in_vec = VK_NULL_HANDLE;    VkDeviceSize in_vec_bytes = 0;
        VkBuffer in_mat = VK_NULL_HANDLE;    VkDeviceSize in_mat_bytes = 0;
        VkBuffer out_vec = VK_NULL_HANDLE;   VkDeviceSize out_vec_bytes = 0;
    };
    /// Rebind (or initially bind) the three SSBOs on the descriptor set.
    bool Bind(const Bindings& b);
    /// One-shot dispatch: `groups_x` workgroups, push_data is `push_words` u32s.
    bool Dispatch(uint32_t groups_x, const void* push_data, uint32_t push_words);

private:
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t qf_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorSet dset_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    uint32_t push_words_ = 0;
};

} } // namespaces
