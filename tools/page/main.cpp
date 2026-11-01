// moefs-page: synthetic end-to-end paged-MoE demo.
// Builds a deterministic Q8 expert blob, then runs a demand-paged loop over
// N iterations x layers: router -> top-K -> page faults -> RAM cache ->
// CUDA-style staging upload under a VRAM residency budget -> quant GEMV FFN.
#include "moefs/moe/paged_moe.hpp"
#include "moefs/prefetch/prefetch.hpp"
#include "moefs/quant/q8.hpp"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <windows.h>
#include <vulkan/vulkan.h>

using moefs::moe::PagedMoEConfig;
using moefs::moe::PagedMoERunner;
using moefs::moe::ExpertBlobWriter;

namespace {

int pick_dev_local(const VkPhysicalDeviceMemoryProperties& mp) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            return (int)i;
    }
    return -1;
}
int pick_host_visible(const VkPhysicalDeviceMemoryProperties& mp) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        VkFlags f = mp.memoryTypes[i].propertyFlags;
        if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return (int)i;
    }
    return -1;
}

struct GpuCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    uint32_t qf = 0;
    moefs::gpu::VulkanResidencyManager residency;
    moefs::gpu::VulkanUploadManager uploader;
    uint32_t dev_local = 0, host_visible = 0;
    bool ok = false;

    bool open() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.pApplicationName = "moefs-page";
        ai.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
        uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> ps(n);
        vkEnumeratePhysicalDevices(inst, &n, ps.data());
        for (auto p : ps) {
            VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(p, &pr);
            if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = p; break; }
        }
        if (!phys) return false;
        uint32_t qn = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> q(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, q.data());
        for (uint32_t i = 0; i < qn; i++)
            if ((q[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
                == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) { qf = i; break; }
        if (qf == UINT32_MAX) return false;
        float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qf; qci.queueCount = 1; qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        VkQueue queue; vkGetDeviceQueue(dev, qf, 0, &queue);
        if (!residency.Init(dev, phys)) return false;
        if (!uploader.Init(dev, phys, queue, qf)) return false;
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        int dl = pick_dev_local(mp), hv = pick_host_visible(mp);
        if (dl < 0 || hv < 0) return false;
        dev_local = (uint32_t)dl; host_visible = (uint32_t)hv;
        ok = true;
        return true;
    }
    void close() {
        if (!dev) return;
        residency.Shutdown();
        uploader.Shutdown();
        vkDeviceWaitIdle(dev);
        vkDestroyDevice(dev, nullptr);
        if (inst) vkDestroyInstance(inst, nullptr);
        dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE; ok = false;
    }
};

} // namespace

int main(int argc, char** argv) {
    PagedMoEConfig cfg;
    int experts = 8, iters = 8, ram_kb = 128, vram_kb = 256, layers = 2;
    int hidden = 128, intermediate = 256; cfg.top_k = 2;
    std::string io_mode = "buffered";
    bool no_gpu = false, do_prefetch = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--experts") experts = atoi(val());
        else if (a == "--hidden") hidden = atoi(val());
        else if (a == "--intermediate") intermediate = atoi(val());
        else if (a == "--topk") cfg.top_k = atoi(val());
        else if (a == "--layers") layers = atoi(val());
        else if (a == "--iters") iters = atoi(val());
        else if (a == "--ram-kb") ram_kb = atoi(val());
        else if (a == "--vram-kb") vram_kb = atoi(val());
        else if (a == "--io") io_mode = val();
        else if (a == "--no-gpu") no_gpu = true;
        else if (a == "--prefetch") do_prefetch = true;
    }
    cfg.num_experts = experts; cfg.layers = layers; cfg.hidden = hidden; cfg.intermediate = intermediate;

    namespace fs = std::filesystem;
    fs::path blob_path = fs::temp_directory_path() / "opencode_paged_moe_demo.xb1";
    std::error_code ec; fs::create_directories(blob_path.parent_path(), ec);

    // deterministic expert blobs
    std::mt19937 g(1234);
    std::uniform_real_distribution<float> wd(-0.5f, 0.5f);
    std::vector<std::vector<uint8_t>> q8((size_t)experts * 3);
    for (int e = 0; e < experts; e++)
        for (int t = 0; t < 3; t++) {
            int rows = t == 2 ? hidden : intermediate;
            int cols = t == 2 ? intermediate : hidden;
            std::vector<float> w((size_t)rows * cols);
            for (auto& v : w) v = wd(g);
            moefs::quant::quantize_rowwise(w.data(), rows, cols, q8[(size_t)e * 3 + t]);
        }
    if (!ExpertBlobWriter::write(blob_path.string(), cfg, q8)) {
        std::fprintf(stderr, "blob write failed\n");
        return 1;
    }
    const uint64_t blob_bytes = fs::file_size(blob_path, ec);

    GpuCtx gpu;
    moefs::gpu::IVramResidencyManager* resid = nullptr;
    moefs::gpu::IVulkanUploadManager* upl = nullptr;
    uint32_t dl = 0, hv = 0;
    if (!no_gpu && gpu.open()) {
        gpu.residency.SetBudget((uint64_t)vram_kb * 1024);
        resid = &gpu.residency;
        upl = &gpu.uploader;
        dl = gpu.dev_local; hv = gpu.host_visible;
    }

    PagedMoERunner run(cfg);
    if (!run.Open(blob_path.string(), io_mode)) { std::fprintf(stderr, "open failed\n"); return 1; }
    run.SetRamBudget((uint64_t)ram_kb * 1024);
    if (resid) run.EnableGpu(resid, upl, dl, hv);

    // Output-invariant prefetch hook (v1 HistoryPrefetcher): observes routed
    // selections and warms predicted next selections within the expert bound.
    moefs::prefetch::HistoryPrefetcher pf;
    if (do_prefetch) run.SetPrefetcher(&pf);

    // deterministic router weights
    {
        std::mt19937 rg(99);
        std::normal_distribution<float> rd(0.f, 0.05f);
        std::vector<float> rw((size_t)layers * experts * hidden);
        for (auto& v : rw) v = rd(rg);
        run.SetRouterWeights(rw);
    }

    std::printf("blob=%llu B io=%s experts=%d hidden=%d inter=%d topk=%d layers=%d ram_budget=%dkb vram_budget=%dskb gpu=%s prefetch=%s\n",
                (unsigned long long)blob_bytes, io_mode.c_str(), experts, hidden, intermediate,
                cfg.top_k, layers, ram_kb, vram_kb, resid ? "on" : "off", do_prefetch ? "on" : "off");

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; it++) {
        std::mt19937 ig((unsigned)(777u + it));
        std::normal_distribution<float> xd(0.f, 1.0f);
        std::vector<float> x((size_t)hidden);
        for (auto& v : x) v = xd(ig);
        for (int l = 0; l < layers; l++) {
            std::vector<float> out((size_t)hidden, 0.f);
            if (!run.RunLayer(x, l, out)) { std::fprintf(stderr, "RunLayer failed\n"); return 1; }
            x = out;
        }
        const auto& s = run.stats();
        std::printf("iter %2d: fetch=%llu hits=%llu disk=%llu vram_res=%llu\n",
                    it, (unsigned long long)s.chunk_fetches, (unsigned long long)s.cache_hits,
                    (unsigned long long)s.disk_bytes_read,
                    (unsigned long long)s.vram_resident_bytes);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const auto& st = run.stats();

    std::printf("\nsummary\n");
    std::printf("  wall: %.3f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
    std::printf("  runs completed: %llu (iters=%d layers=%d)\n",
                (unsigned long long)st.runs_completed, iters, layers);
    std::printf("  disk reads: %llu B (blob = %llu B)\n",
                (unsigned long long)st.disk_bytes_read, (unsigned long long)blob_bytes);
    std::printf("  fetches: %llu  cache hits: %llu  ram evictions: %llu\n",
                (unsigned long long)st.chunk_fetches, (unsigned long long)st.cache_hits,
                (unsigned long long)st.ram_evictions);
    std::printf("  quant GEMV rows: %llu\n", (unsigned long long)st.quant_gemv_rows);
    if (do_prefetch) {
        std::printf("  prefetch: events=%llu fetches=%llu warm-bytes=%llu (demand=%llu B)\n",
                    (unsigned long long)st.prefetch_events, (unsigned long long)st.prefetch_fetches,
                    (unsigned long long)st.prefetch_bytes_read,
                    (unsigned long long)(st.disk_bytes_read - st.prefetch_bytes_read));
    }
    if (resid) {
        std::printf("  gpu allocs: %llu  gpu evictions: %llu  vram resident: %llu B / budget %dkb\n",
                    (unsigned long long)st.gpu_allocs, (unsigned long long)st.gpu_evictions,
                    (unsigned long long)st.vram_resident_bytes, vram_kb);
    } else {
        std::printf("  gpu: disabled\n");
    }
    std::printf("  ram cache now: %llu B resident\n", (unsigned long long)run.ram_used_bytes());
    run.Close();
    gpu.close();
    std::remove(blob_path.string().c_str());
    return 0;
}
