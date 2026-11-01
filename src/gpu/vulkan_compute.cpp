#include "moefs/gpu/vulkan_compute.hpp"
#include <cstring>

namespace moefs { namespace gpu {

bool VulkanComputePipeline::Load(VkDevice device, uint32_t queue_family, VkQueue queue,
                                 const uint8_t* spirv, size_t spirv_bytes, uint32_t push_constant_words) {
    Shutdown();
    // SPIR-V sanity: magic word, 4-byte multiple, non-trivial.
    if (!spirv || spirv_bytes < 20 || spirv_bytes % 4 != 0) return false;
    uint32_t magic = 0;
    std::memcpy(&magic, spirv, 4);
    if (magic != 0x07230203) return false;
    if (push_constant_words == 0 || push_constant_words > 32) return false;

    device_ = device;
    qf_ = queue_family;
    queue_ = queue;
    push_words_ = push_constant_words;

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spirv_bytes;
    smci.pCode = reinterpret_cast<const uint32_t*>(spirv);
    VkShaderModule smod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &smod) != VK_SUCCESS) {
        Shutdown(); return false;
    }

    // 3 storage-buffer bindings, compute stage.
    VkDescriptorSetLayoutBinding b[3]{};
    for (uint32_t i = 0; i < 3; i++) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = 3;
    dlci.pBindings = b;
    if (vkCreateDescriptorSetLayout(device_, &dlci, nullptr, &dsl_) != VK_SUCCESS) {
        vkDestroyShaderModule(device_, smod, nullptr); Shutdown(); return false;
    }

    VkPushConstantRange pc{};
    pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.offset = 0;
    pc.size = push_words_ * sizeof(uint32_t);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pc;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &layout_) != VK_SUCCESS) {
        vkDestroyShaderModule(device_, smod, nullptr); Shutdown(); return false;
    }

    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = smod;
    stage.pName = "main";
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = stage;
    cpci.layout = layout_;
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline_) != VK_SUCCESS) {
        vkDestroyShaderModule(device_, smod, nullptr); Shutdown(); return false;
    }
    vkDestroyShaderModule(device_, smod, nullptr); // module may die post-pipeline

    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ps.descriptorCount = 3;
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &dpool_) != VK_SUCCESS) { Shutdown(); return false; }
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl_;
    if (vkAllocateDescriptorSets(device_, &dsai, &dset_) != VK_SUCCESS) { Shutdown(); return false; }

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = qf_;
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(device_, &cpi, nullptr, &pool_) != VK_SUCCESS) { Shutdown(); return false; }
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd_) != VK_SUCCESS) { Shutdown(); return false; }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) { Shutdown(); return false; }
    return true;
}

void VulkanComputePipeline::Shutdown() {
    if (device_ == VK_NULL_HANDLE) return;
    if (fence_) vkDestroyFence(device_, fence_, nullptr);
    if (dsl_ && dset_) vkFreeDescriptorSets(device_, dpool_, 1, &dset_); // pool owns memory; free keeps atomics tidy
    if (dpool_) vkDestroyDescriptorPool(device_, dpool_, nullptr);
    if (pipeline_) vkDestroyPipeline(device_, pipeline_, nullptr);
    if (layout_) vkDestroyPipelineLayout(device_, layout_, nullptr);
    if (dsl_) vkDestroyDescriptorSetLayout(device_, dsl_, nullptr);
    if (pool_) vkDestroyCommandPool(device_, pool_, nullptr);
    device_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    fence_ = VK_NULL_HANDLE; pool_ = VK_NULL_HANDLE; cmd_ = VK_NULL_HANDLE;
    dpool_ = VK_NULL_HANDLE; dsl_ = VK_NULL_HANDLE; dset_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE; pipeline_ = VK_NULL_HANDLE;
    push_words_ = 0;
}

bool VulkanComputePipeline::Bind(const Bindings& bn) {
    if (dpool_ == VK_NULL_HANDLE || dset_ == VK_NULL_HANDLE) return false;
    if (bn.in_vec == VK_NULL_HANDLE || bn.in_mat == VK_NULL_HANDLE || bn.out_vec == VK_NULL_HANDLE) return false;
    if (bn.in_vec_bytes == 0 || bn.in_mat_bytes == 0 || bn.out_vec_bytes == 0) return false;
    VkDescriptorBufferInfo info[3]{
        {bn.in_vec, 0, bn.in_vec_bytes},
        {bn.in_mat, 0, bn.in_mat_bytes},
        {bn.out_vec, 0, bn.out_vec_bytes},
    };
    VkWriteDescriptorSet w[3]{};
    for (uint32_t i = 0; i < 3; i++) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = dset_;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(device_, 3, w, 0, nullptr);
    return true;
}

bool VulkanComputePipeline::Dispatch(uint32_t groups_x, const void* push_data, uint32_t push_words) {
    if (!pipeline_ || !queue_ || !cmd_ || !fence_) return false;
    if (!push_data || push_words != push_words_) return false;
    if (groups_x == 0) return false;

    if (vkResetCommandBuffer(cmd_, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_,
                            0, 1, &dset_, 0, nullptr);
    vkCmdPushConstants(cmd_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       push_words_ * sizeof(uint32_t), push_data);
    vkCmdDispatch(cmd_, groups_x, 1, 1);
    if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) return false;

    vkResetFences(device_, 1, &fence_);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    if (vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) return false;
    if (vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    return true;
}

} } // namespaces
