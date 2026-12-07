#include "reference.hpp"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <thread>
#include <unistd.h>

static void check(hsa_status_t status, const char* operation) {
    if (status == HSA_STATUS_SUCCESS) return;
    const char* message = nullptr;
    hsa_status_string(status, &message);
    throw std::runtime_error(std::string(operation) + ": " +
                             (message ? message : "unknown HSA error"));
}
#define HSA(call) check((call), #call)

struct alignas(8) Args {
    uint64_t output;
    uint32_t a, b, c, padding;
};
static_assert(sizeof(Args) == 24 && offsetof(Args, a) == 8 && offsetof(Args, c) == 16);
static_assert(sizeof(void*) == 8 && std::endian::native == std::endian::little);

struct Runtime {
    bool initialized = false;
    int fd = -1;
    hsa_agent_t gpu{}, cpu{};
    unsigned gpu_count = 0;
    hsa_amd_memory_pool_t pool{};
    hsa_code_object_reader_t reader{};
    hsa_executable_t executable{};
    hsa_queue_t* queue = nullptr;
    hsa_signal_t completion{};
    Args* args = nullptr;
    uint32_t* output = nullptr;
    std::atomic<hsa_status_t> queue_error{HSA_STATUS_SUCCESS};

    ~Runtime() {
        if (queue) hsa_queue_destroy(queue);
        if (completion.handle) hsa_signal_destroy(completion);
        if (args) hsa_amd_memory_pool_free(args);
        if (output) hsa_amd_memory_pool_free(output);
        if (executable.handle) hsa_executable_destroy(executable);
        if (reader.handle) hsa_code_object_reader_destroy(reader);
        if (fd >= 0) close(fd);
        if (initialized) hsa_shut_down();
    }
};

static hsa_status_t find_agent(hsa_agent_t agent, void* data) {
    auto& r = *static_cast<Runtime*>(data);
    hsa_device_type_t device;
    auto status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &device);
    if (status != HSA_STATUS_SUCCESS) return status;
    char name[64]{};
    status = hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
    if (status != HSA_STATUS_SUCCESS) return status;
    if (device == HSA_DEVICE_TYPE_CPU && !r.cpu.handle) r.cpu = agent;
    if (device == HSA_DEVICE_TYPE_GPU) {
        std::cout << "GPU agent: " << name << '\n';
        if (std::strcmp(name, "gfx1010") == 0) {
            r.gpu = agent;
            ++r.gpu_count;
        }
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void* data) {
    auto& r = *static_cast<Runtime*>(data);
    hsa_amd_segment_t segment;
    auto status = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
    if (status != HSA_STATUS_SUCCESS || segment != HSA_AMD_SEGMENT_GLOBAL) return status;
    uint32_t flags;
    bool allocatable;
    status = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    if (status != HSA_STATUS_SUCCESS) return status;
    status = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                       &allocatable);
    if (status != HSA_STATUS_SUCCESS) return status;
    constexpr uint32_t required = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED |
                                  HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT;
    if (allocatable && (flags & required) == required) r.pool = pool;
    return HSA_STATUS_SUCCESS;
}

static void run(Runtime& r, const std::string& mode, bool suite) {
    hsa_executable_symbol_t symbol{};
    HSA(hsa_executable_get_symbol_by_name(r.executable, (mode + ".kd").c_str(), &r.gpu, &symbol));
    uint64_t object;
    uint32_t kernarg_size, kernarg_align, private_size, group_size;
    HSA(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &object));
    HSA(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size));
    HSA(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT, &kernarg_align));
    HSA(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &private_size));
    HSA(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &group_size));
    // ROCr can report a stricter alignment (16) than the metadata's 8 bytes.
    if (kernarg_size != sizeof(Args) || !kernarg_align ||
        reinterpret_cast<uintptr_t>(r.args) % kernarg_align || private_size || group_size)
        throw std::runtime_error("Unexpected kernel ABI; refusing dispatch");

    unsigned index = 0;
    for (auto t : test_cases(mode, suite)) {
        const uint32_t expected = reference(mode, t);
        r.output[0] = 0x12345678;
        r.output[1] = 0xdeadbeef;
        r.output[2] = 0x87654321;
        *r.args = {reinterpret_cast<uint64_t>(r.output + 1), t.a, t.b, t.c, 0};
        hsa_signal_store_relaxed(r.completion, 1);
        // Flush the exact inputs before submission so a fault leaves useful evidence.
        std::printf("SUBMIT %s[%u] a=%08x b=%08x c=%08x expected=%08x initial_v0=13579bdf\n",
                    mode.c_str(), index, t.a, t.b, t.c, expected);
        std::fflush(stdout);

        const uint64_t write = hsa_queue_add_write_index_relaxed(r.queue, 1);
        auto* slot = static_cast<hsa_kernel_dispatch_packet_t*>(r.queue->base_address) +
                     (write & (r.queue->size - 1));
        hsa_kernel_dispatch_packet_t packet{};
        packet.setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        packet.workgroup_size_x = packet.workgroup_size_y = packet.workgroup_size_z = 1;
        packet.grid_size_x = packet.grid_size_y = packet.grid_size_z = 1;
        packet.kernel_object = object;
        packet.kernarg_address = r.args;
        packet.completion_signal = r.completion;
        // Publish header+setup atomically LAST; the queue may already be polling.
        std::memcpy(reinterpret_cast<char*>(slot) + 4,
                    reinterpret_cast<const char*>(&packet) + 4, sizeof(packet) - 4);
        const uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
            (1 << HSA_PACKET_HEADER_BARRIER) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        __atomic_store_n(reinterpret_cast<uint32_t*>(slot),
                         uint32_t(header) | (uint32_t(packet.setup) << 16), __ATOMIC_RELEASE);
        hsa_signal_store_screlease(r.queue->doorbell_signal, write);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            const auto error = r.queue_error.load(std::memory_order_acquire);
            const auto signal = hsa_signal_load_scacquire(r.completion);
            if (error != HSA_STATUS_SUCCESS || signal < 0 ||
                std::chrono::steady_clock::now() >= deadline) {
                std::fprintf(stderr, "FAULT/TIMEOUT: queue_status=0x%x signal=%lld. "
                    "Stopping without runtime teardown or retry; GPU recovery is not guaranteed.\n",
                    unsigned(error), static_cast<long long>(signal));
                std::fflush(nullptr);
                // Teardown/freeing memory with a pending dispatch can block or race the GPU.
                std::_Exit(2);
            }
            if (signal == 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const uint32_t actual = r.output[1];
        if (actual != expected || r.output[0] != 0x12345678 || r.output[2] != 0x87654321) {
            std::fprintf(stderr, "FAIL %s[%u] actual=%08x expected=%08x guards=%08x,%08x\n",
                         mode.c_str(), index, actual, expected, r.output[0], r.output[2]);
            if (mode != "baseline" && r.output[0] == 0x12345678 && r.output[2] == 0x87654321) {
                if (actual == 0x13579bdf)
                    std::fprintf(stderr, "DIAGNOSTIC: destination marker retained; consistent with "
                        "the dot instruction leaving v0 unchanged, not proof of a no-op.\n");
                else if (actual == 0)
                    std::fprintf(stderr, "DIAGNOSTIC: zero returned instead of the nonzero "
                        "destination marker; not explained by simply leaving v0 unchanged.\n");
            }
            throw std::runtime_error("Numerical mismatch or overwritten guard; no further launches");
        }
        std::printf("PASS %s[%u] actual=%08x\n", mode.c_str(), index++, actual);
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "Usage: probe KERNELS.hsaco MODE [--suite] [--allow-unsupported]\n"
                     "Modes: baseline, dot2_f16, dot2_i16, dot2_u16,\n"
                     "       dot4_i8, dot4_u8, dot8_i4, dot8_u4.\n"
                     "Default: one vector. --suite: fixed + 256 deterministic random vectors.\n"
                     "Dot probes require --allow-unsupported and run a baseline first.\n"
                     "Undocumented instructions can hang the GPU or require a reboot.\n";
        return 0;
    }
    try {
        if (argc < 3) throw std::runtime_error("Use --help for usage; no dispatch by default");
        const std::string mode = argv[2];
        const auto valid = [&] {
            for (const std::string_view m : {"baseline", "dot2_f16", "dot2_i16", "dot2_u16",
                                             "dot4_i8", "dot4_u8", "dot8_i4", "dot8_u4"})
                if (mode == m) return true;
            return false;
        };
        if (!valid())
            throw std::runtime_error("Unknown mode: " + mode + " (see --help)");
        bool suite = false, allow = false;
        for (int i = 3; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--suite") suite = true;
            else if (option == "--allow-unsupported") allow = true;
            else throw std::runtime_error("Unknown option: " + std::string(option));
        }
        if (mode != "baseline" && !allow)
            throw std::runtime_error("Dot dispatch requires --allow-unsupported (GPU hang/reset risk)");
        if (std::getenv("HSA_OVERRIDE_GFX_VERSION"))
            throw std::runtime_error("Unset HSA_OVERRIDE_GFX_VERSION; target spoofing invalidates this test");
        Runtime r;
        HSA(hsa_init());
        r.initialized = true;
        uint16_t major, minor;
        HSA(hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MAJOR, &major));
        HSA(hsa_system_get_info(HSA_SYSTEM_INFO_VERSION_MINOR, &minor));
        std::cout << "HSA API " << major << '.' << minor << "; code object: " << argv[1] << '\n';
        HSA(hsa_iterate_agents(find_agent, &r));
        if (r.gpu_count != 1 || !r.cpu.handle)
            throw std::runtime_error("Need exactly one visible gfx1010 GPU and a CPU agent");
        uint32_t bdf, chip;
        HSA(hsa_agent_get_info(r.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf));
        HSA(hsa_agent_get_info(r.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_CHIP_ID), &chip));
        std::printf("GPU BDF=0x%x chip_id=0x%x (verify physical identity with lspci)\n", bdf, chip);
        HSA(hsa_amd_agent_iterate_memory_pools(r.cpu, find_pool, &r));
        if (!r.pool.handle) throw std::runtime_error("No CPU fine-grained kernarg memory pool");
        void* allocation = nullptr;
        HSA(hsa_amd_memory_pool_allocate(r.pool, sizeof(Args), 0, &allocation));
        r.args = static_cast<Args*>(allocation);
        HSA(hsa_amd_agents_allow_access(1, &r.gpu, nullptr, r.args));
        HSA(hsa_amd_memory_pool_allocate(r.pool, 3 * sizeof(uint32_t), 0, &allocation));
        r.output = static_cast<uint32_t*>(allocation);
        HSA(hsa_amd_agents_allow_access(1, &r.gpu, nullptr, r.output));

        r.fd = open(argv[1], O_RDONLY);
        if (r.fd < 0) throw std::runtime_error("Cannot open code object: " + std::string(argv[1]));
        HSA(hsa_code_object_reader_create_from_file(r.fd, &r.reader));
        HSA(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR,
                                      nullptr, &r.executable));
        HSA(hsa_executable_load_agent_code_object(r.executable, r.gpu, r.reader, nullptr, nullptr));
        HSA(hsa_executable_freeze(r.executable, nullptr));
        uint32_t minimum, maximum;
        HSA(hsa_agent_get_info(r.gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &minimum));
        HSA(hsa_agent_get_info(r.gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &maximum));
        const uint32_t queue_size = std::min(maximum, std::max(minimum, uint32_t(64)));
        HSA(hsa_queue_create(r.gpu, queue_size, HSA_QUEUE_TYPE_SINGLE,
            [](hsa_status_t status, hsa_queue_t*, void* data) {
                static_cast<Runtime*>(data)->queue_error.store(status, std::memory_order_release);
            }, &r, 0, 0, &r.queue));
        HSA(hsa_signal_create(1, 0, nullptr, &r.completion));
        if (mode != "baseline") run(r, "baseline", false);
        run(r, mode, suite);
        std::cout << "Completed successfully. Results apply only to this device and tested inputs.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
