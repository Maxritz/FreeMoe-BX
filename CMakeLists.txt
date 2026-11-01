cmake_minimum_required(VERSION 3.16)
project(moefs CXX)
find_package(Vulkan REQUIRED)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(moefs_core STATIC
    src/common/crc.cpp
    src/common/sha256.cpp
    src/gguf/gguf_reader.cpp
    src/index/sidecar.cpp
    src/storage/storage_reader.cpp
    src/cache/cache.cpp
    src/freemoe/tiny_train.cpp
    src/freemoe/transformer_train.cpp
    src/freemoe/math.cpp
    src/freemoe/vision.cpp
    src/storage/unbuffered_reader.cpp
    src/prefetch/prefetch.cpp
    src/moe/router.cpp
    src/moe/moe_layer.cpp
    src/moe/paged_moe.cpp
    src/quant/q8.cpp
    src/gpu/vulkan_residency.cpp
    src/gpu/vulkan_upload.cpp
)
target_include_directories(moefs_core PUBLIC include ${Vulkan_INCLUDE_DIRS})
target_link_libraries(moefs_core PUBLIC ${Vulkan_LIBRARIES})

add_executable(moefs-index tools/index/main.cpp)
target_link_libraries(moefs-index moefs_core)

add_executable(moefs-verify tools/verify/main.cpp)
target_link_libraries(moefs-verify moefs_core)

add_executable(moefs-inspect tools/inspect/main.cpp)
target_link_libraries(moefs-inspect moefs_core)

add_executable(moefs-bench tools/bench/main.cpp)
target_link_libraries(moefs-bench moefs_core)

add_executable(moefs-gputest tools/gputest/main.cpp)
target_link_libraries(moefs-gputest moefs_core)

add_executable(moefs-dbg tools/dbg/main.cpp)
target_link_libraries(moefs-dbg moefs_core)

add_executable(moefs-shatest tools/shatest/main.cpp)
target_link_libraries(moefs-shatest moefs_core)

# Doxygen documentation target
find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_SOURCE_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Generating Doxygen documentation"
        VERBATIM)
endif()

add_executable(moefs-train tools/train/main.cpp)
target_link_libraries(moefs-train moefs_core)

add_executable(moefs-train-transformer tools/train_transformer/main.cpp)
target_link_libraries(moefs-train-transformer moefs_core)

add_executable(moefs-page tools/page/main.cpp)
target_link_libraries(moefs-page moefs_core)

enable_testing()
add_executable(moefs_cache_test tests/unit/test_cache.cpp)
target_link_libraries(moefs_cache_test moefs_core)
add_test(NAME moefs_cache_test COMMAND moefs_cache_test)

add_executable(moefs_gguf_test tests/unit/test_gguf.cpp)
target_link_libraries(moefs_gguf_test moefs_core)
add_test(NAME moefs_gguf_test COMMAND moefs_gguf_test)

add_executable(moefs_adapter_test tests/unit/test_adapter.cpp)
target_link_libraries(moefs_adapter_test moefs_core)
add_test(NAME moefs_adapter_test COMMAND moefs_adapter_test)

add_executable(moefs_sidecar_test tests/unit/test_sidecar.cpp)
target_link_libraries(moefs_sidecar_test moefs_core)
add_test(NAME moefs_sidecar_test COMMAND moefs_sidecar_test)

add_executable(moefs_paged_moe_test tests/unit/test_paged_moe.cpp)
target_link_libraries(moefs_paged_moe_test moefs_core)
add_test(NAME moefs_paged_moe_test COMMAND moefs_paged_moe_test)

add_executable(moefs_quant_int8_test tests/unit/test_quant_int8.cpp)
target_link_libraries(moefs_quant_int8_test moefs_core)
add_test(NAME moefs_quant_int8_test COMMAND moefs_quant_int8_test)

add_executable(moefs_sidecar_expert_test tests/unit/test_sidecar_expert.cpp)
target_link_libraries(moefs_sidecar_expert_test moefs_core)
add_test(NAME moefs_sidecar_expert_test COMMAND moefs_sidecar_expert_test)

add_executable(moefs_prefetch_test tests/unit/test_prefetch.cpp)
target_link_libraries(moefs_prefetch_test moefs_core)
add_test(NAME moefs_prefetch_test COMMAND moefs_prefetch_test)

add_executable(moefs_paged_source_test tests/unit/test_paged_source.cpp)
target_link_libraries(moefs_paged_source_test moefs_core)
add_test(NAME moefs_paged_source_test COMMAND moefs_paged_source_test)
