#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#if defined(__has_include)
#if !__has_include(<vulkan/vulkan.h>)
#error "Vulkan headers (<vulkan/vulkan.h>) are required when the nsh-whisper vulkan feature is enabled"
#endif
#endif
#include <vulkan/vulkan.h>

extern "C" void * ggml_backend_vk_reg(void);
extern "C" int ggml_backend_vk_get_device_count(void);
extern "C" void ggml_backend_vk_get_device_description(
    int device,
    char * description,
    std::size_t description_size
);
extern "C" void * ggml_backend_vk_buffer_type(std::size_t dev_num);

static constexpr std::size_t NSH_GGML_VK_MAX_DEVICES = 16;

static void write_err(char * err_buf, std::size_t err_buf_len, const char * msg) {
    if (err_buf != nullptr && err_buf_len > 0) {
        std::snprintf(err_buf, err_buf_len, "%s", msg);
    }
}

struct ScopedVkInstance {
    VkInstance handle = VK_NULL_HANDLE;
    ~ScopedVkInstance() {
        if (handle != VK_NULL_HANDLE) {
            vkDestroyInstance(handle, nullptr);
        }
    }
};

struct ScopedVkDevice {
    VkDevice handle = VK_NULL_HANDLE;
    ~ScopedVkDevice() {
        if (handle != VK_NULL_HANDLE) {
            vkDestroyDevice(handle, nullptr);
        }
    }
};

static bool check_physical_device_ready(
    VkPhysicalDevice phys,
    char * err_buf,
    std::size_t err_buf_len
) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    if (props.apiVersion < VK_API_VERSION_1_2) {
        write_err(err_buf, err_buf_len, "Vulkan physical device requires API version >= 1.2");
        return false;
    }

    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &vk11;
    vkGetPhysicalDeviceFeatures2(phys, &features2);
    if (vk11.storageBuffer16BitAccess != VK_TRUE) {
        write_err(err_buf, err_buf_len, "Vulkan device does not support 16-bit storage");
        return false;
    }

    uint32_t ext_count = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "failed to query Vulkan device extensions");
        return false;
    }
    std::vector<VkExtensionProperties> exts(ext_count);
    if (ext_count > 0 &&
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data()) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "failed to enumerate Vulkan device extensions");
        return false;
    }
    bool has_16bit_storage = false;
    bool has_portability_subset = false;
#ifdef GGML_VULKAN_VALIDATE
    bool has_shader_non_semantic_info = false;
#endif
    for (const auto & ext : exts) {
        if (std::strcmp(ext.extensionName, "VK_KHR_16bit_storage") == 0) {
            has_16bit_storage = true;
        } else if (std::strcmp(ext.extensionName, "VK_KHR_portability_subset") == 0) {
            has_portability_subset = true;
        }
#ifdef GGML_VULKAN_VALIDATE
        else if (std::strcmp(ext.extensionName, "VK_KHR_shader_non_semantic_info") == 0) {
            has_shader_non_semantic_info = true;
        }
#endif
    }
    if (!has_16bit_storage) {
        write_err(err_buf, err_buf_len, "Vulkan device lacks required VK_KHR_16bit_storage extension");
        return false;
    }
#ifdef GGML_VULKAN_VALIDATE
    if (!has_shader_non_semantic_info) {
        write_err(
            err_buf,
            err_buf_len,
            "Vulkan device lacks required VK_KHR_shader_non_semantic_info extension for GGML_VULKAN_VALIDATE"
        );
        return false;
    }
#endif

    uint32_t queue_family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &queue_family_count, nullptr);
    if (queue_family_count == 0) {
        write_err(err_buf, err_buf_len, "Vulkan device exposes no queue families");
        return false;
    }
    std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &queue_family_count, queue_families.data());
    uint32_t compute_family = UINT32_MAX;
    for (uint32_t i = 0; i < queue_family_count; ++i) {
        if (queue_families[i].queueCount > 0 &&
            (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            compute_family = i;
            break;
        }
    }
    if (compute_family == UINT32_MAX) {
        write_err(err_buf, err_buf_len, "Vulkan device exposes no compute queue family");
        return false;
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = compute_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    VkPhysicalDeviceVulkan11Features req_vk11{};
    req_vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    req_vk11.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceFeatures2 req_features2{};
    req_features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    req_features2.pNext = &req_vk11;

    std::vector<const char *> req_exts = { "VK_KHR_16bit_storage" };
#ifdef GGML_VULKAN_VALIDATE
    req_exts.push_back("VK_KHR_shader_non_semantic_info");
#endif
    if (has_portability_subset) {
        req_exts.push_back("VK_KHR_portability_subset");
    }
    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &req_features2;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = static_cast<uint32_t>(req_exts.size());
    dev_info.ppEnabledExtensionNames = req_exts.data();

    ScopedVkDevice test_dev;
    VkResult create_res = vkCreateDevice(phys, &dev_info, nullptr, &test_dev.handle);
    if (create_res != VK_SUCCESS || test_dev.handle == VK_NULL_HANDLE) {
        write_err(err_buf, err_buf_len, "Vulkan dry-run logical device creation failed");
        return false;
    }
    return true;
}

static bool ggml_vk_device_is_supported_probe(VkPhysicalDevice phys) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    if (props.apiVersion < VK_API_VERSION_1_1) {
        return false;
    }
    VkPhysicalDeviceVulkan11Features vk11_features{};
    vk11_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &vk11_features;
    vkGetPhysicalDeviceFeatures2(phys, &features2);
    return vk11_features.storageBuffer16BitAccess == VK_TRUE;
}

static int ggml_vk_driver_priority(uint32_t vendor_id, VkDriverId driver_id) {
    // Mirrors `ggml-vulkan.cpp:5552-5576` (smaller number -> higher priority).
    constexpr uint32_t kVendorAmd = 0x1002;
    constexpr uint32_t kVendorIntel = 0x8086;
    constexpr uint32_t kVendorNvidia = 0x10DE;
    switch (vendor_id) {
        case kVendorAmd:
            if (driver_id == VK_DRIVER_ID_MESA_RADV) return 1;
            if (driver_id == VK_DRIVER_ID_AMD_OPEN_SOURCE) return 2;
            if (driver_id == VK_DRIVER_ID_AMD_PROPRIETARY) return 3;
            break;
        case kVendorIntel:
            if (driver_id == VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA) return 1;
            if (driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS) return 2;
            break;
        case kVendorNvidia:
            if (driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY) return 1;
#if defined(VK_API_VERSION_1_3) && VK_HEADER_VERSION >= 235
            if (driver_id == VK_DRIVER_ID_MESA_NVK) return 2;
#endif
            break;
        default:
            break;
    }
    if (driver_id == VK_DRIVER_ID_MESA_DOZEN) {
        return 100;
    }
    return std::numeric_limits<int>::max();
}

// Mirrors `ggml_vk_instance_init` (`ggml-vulkan.cpp:5506-5607`) so preflight checks the exact
// physical device and ICD `ggml_vk_get_device(dev_num)` will initialize.
static std::vector<std::size_t> select_ggml_vk_device_indices(
    const std::vector<VkPhysicalDevice> & phys_devices
) {
    std::vector<std::size_t> selected;
    for (std::size_t i = 0; i < phys_devices.size(); ++i) {
        VkPhysicalDeviceProperties base_props{};
        vkGetPhysicalDeviceProperties(phys_devices[i], &base_props);
        if ((base_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
             base_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
            !ggml_vk_device_is_supported_probe(phys_devices[i])) {
            continue;
        }

        VkPhysicalDeviceIDProperties new_id{};
        new_id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceDriverProperties new_driver{};
        new_driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        new_driver.pNext = &new_id;
        VkPhysicalDeviceProperties2 new_props{};
        new_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        new_props.pNext = &new_driver;
        vkGetPhysicalDeviceProperties2(phys_devices[i], &new_props);

        auto existing = std::find_if(
            selected.begin(),
            selected.end(),
            [&phys_devices, &new_id](std::size_t k) {
                VkPhysicalDeviceIDProperties old_id{};
                old_id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
                VkPhysicalDeviceProperties2 old_props{};
                old_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                old_props.pNext = &old_id;
                vkGetPhysicalDeviceProperties2(phys_devices[k], &old_props);

                bool eq = std::memcmp(old_id.deviceUUID, new_id.deviceUUID, VK_UUID_SIZE) == 0;
                if (!eq && old_id.deviceLUIDValid && new_id.deviceLUIDValid) {
                    eq = std::memcmp(old_id.deviceLUID, new_id.deviceLUID, VK_LUID_SIZE) == 0;
                }
                return eq;
            }
        );

        if (existing == selected.end()) {
            selected.push_back(i);
        } else {
            VkPhysicalDeviceDriverProperties old_driver{};
            old_driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            VkPhysicalDeviceProperties2 old_props{};
            old_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            old_props.pNext = &old_driver;
            vkGetPhysicalDeviceProperties2(phys_devices[*existing], &old_props);

            const int old_prio = ggml_vk_driver_priority(
                old_props.properties.vendorID, old_driver.driverID
            );
            const int new_prio = ggml_vk_driver_priority(
                old_props.properties.vendorID, new_driver.driverID
            );
            if (new_prio < old_prio) {
                selected.erase(existing);
                selected.push_back(i);
            }
        }
    }

    if (selected.empty()) {
        for (std::size_t i = 0; i < phys_devices.size(); ++i) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys_devices[i], &props);
            if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
                selected.push_back(i);
                break;
            }
        }
    }
    return selected;
}

// Performs a side-effect-free Vulkan preflight using temporary handles so unsupported devices
// never enter `ggml_vk_get_device`, which stores a partially-initialized `vk_device_struct` in
// global `vk_instance.devices[idx]` prior to throwing and would crash during process teardown.
static bool preflight_vk_device(
    std::size_t dev_num,
    char * err_buf,
    std::size_t err_buf_len
) {
    uint32_t instance_version = 0;
    if (vkEnumerateInstanceVersion(&instance_version) != VK_SUCCESS ||
        instance_version < VK_API_VERSION_1_2) {
        write_err(err_buf, err_buf_len, "Vulkan 1.2 runtime is required");
        return false;
    }

    std::vector<const char *> instance_exts;
    VkInstanceCreateFlags instance_flags = 0;
#ifdef __APPLE__
    uint32_t inst_ext_count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &inst_ext_count, nullptr) == VK_SUCCESS &&
        inst_ext_count > 0) {
        std::vector<VkExtensionProperties> inst_exts(inst_ext_count);
        if (vkEnumerateInstanceExtensionProperties(nullptr, &inst_ext_count, inst_exts.data()) == VK_SUCCESS) {
            for (const auto & ext : inst_exts) {
                if (std::strcmp(ext.extensionName, "VK_KHR_portability_enumeration") == 0) {
                    instance_exts.push_back("VK_KHR_portability_enumeration");
                    instance_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
                    break;
                }
            }
        }
    }
#endif

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "nsh-whisper-preflight";
    app_info.applicationVersion = 1;
    app_info.apiVersion = instance_version;

    VkInstanceCreateInfo inst_info{};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.flags = instance_flags;
    inst_info.pApplicationInfo = &app_info;
    inst_info.enabledExtensionCount = static_cast<uint32_t>(instance_exts.size());
    inst_info.ppEnabledExtensionNames = instance_exts.empty() ? nullptr : instance_exts.data();

    ScopedVkInstance inst;
    if (vkCreateInstance(&inst_info, nullptr, &inst.handle) != VK_SUCCESS ||
        inst.handle == VK_NULL_HANDLE) {
        write_err(err_buf, err_buf_len, "failed to create temporary Vulkan preflight instance");
        return false;
    }

    uint32_t phys_count = 0;
    if (vkEnumeratePhysicalDevices(inst.handle, &phys_count, nullptr) != VK_SUCCESS || phys_count == 0) {
        write_err(err_buf, err_buf_len, "no Vulkan physical devices available");
        return false;
    }
    std::vector<VkPhysicalDevice> phys_devices(phys_count);
    if (vkEnumeratePhysicalDevices(inst.handle, &phys_count, phys_devices.data()) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "failed to enumerate Vulkan physical devices");
        return false;
    }

    const char * visible_env = std::getenv("GGML_VK_VISIBLE_DEVICES");
    if (visible_env != nullptr) {
        std::string list(visible_env);
        for (char & c : list) {
            if (c == ',') {
                c = ' ';
            }
        }
        std::stringstream ss(list);
        std::vector<std::size_t> visible;
        std::size_t idx = 0;
        while (ss >> idx) {
            visible.push_back(idx);
        }
        if (dev_num >= visible.size() || visible[dev_num] >= phys_devices.size()) {
            write_err(err_buf, err_buf_len, "Vulkan visible device index out of range");
            return false;
        }
        return check_physical_device_ready(phys_devices[visible[dev_num]], err_buf, err_buf_len);
    }

    char target_desc[256] = {};
    ggml_backend_vk_get_device_description(static_cast<int>(dev_num), target_desc, sizeof(target_desc));
    if (target_desc[0] == '\0') {
        write_err(err_buf, err_buf_len, "Vulkan device description unavailable");
        return false;
    }

    const std::vector<std::size_t> selected = select_ggml_vk_device_indices(phys_devices);
    if (dev_num >= selected.size()) {
        write_err(err_buf, err_buf_len, "Vulkan device index out of range during preflight");
        return false;
    }

    VkPhysicalDevice target_phys = phys_devices[selected[dev_num]];
    VkPhysicalDeviceProperties target_props{};
    vkGetPhysicalDeviceProperties(target_phys, &target_props);
    if (std::strcmp(target_props.deviceName, target_desc) != 0) {
        write_err(err_buf, err_buf_len, "Vulkan preflight device selection does not match ggml-vulkan device");
        return false;
    }
    return check_physical_device_ready(target_phys, err_buf, err_buf_len);
}

extern "C" void * nsh_whisper_probe_vk_reg(void) {
    return ggml_backend_vk_reg();
}

extern "C" int nsh_whisper_probe_vk_device(
    std::size_t dev_num,
    char * err_buf,
    std::size_t err_buf_len
) {
    if (dev_num >= NSH_GGML_VK_MAX_DEVICES) {
        if (err_buf != nullptr && err_buf_len > 0) {
            std::snprintf(
                err_buf,
                err_buf_len,
                "Vulkan device %zu exceeds GGML_VK_MAX_DEVICES (%zu)",
                dev_num,
                NSH_GGML_VK_MAX_DEVICES
            );
        }
        return 1;
    }

    try {
        int total = ggml_backend_vk_get_device_count();
        if (total <= 0 || dev_num >= static_cast<std::size_t>(total)) {
            if (err_buf != nullptr && err_buf_len > 0) {
                std::snprintf(
                    err_buf,
                    err_buf_len,
                    "Vulkan device %zu is unavailable (detected %d device(s))",
                    dev_num,
                    total < 0 ? 0 : total
                );
            }
            return 1;
        }

        if (!preflight_vk_device(dev_num, err_buf, err_buf_len)) {
            return 1;
        }

        void * buft = ggml_backend_vk_buffer_type(dev_num);
        if (buft == nullptr) {
            if (err_buf != nullptr && err_buf_len > 0) {
                std::snprintf(
                    err_buf,
                    err_buf_len,
                    "Vulkan buffer type unavailable for device %zu",
                    dev_num
                );
            }
            return 1;
        }
        return 0;
    } catch (const std::exception & e) {
        write_err(err_buf, err_buf_len, e.what());
        return 1;
    } catch (...) {
        write_err(err_buf, err_buf_len, "unknown C++ exception during Vulkan device initialization");
        return 1;
    }
}
