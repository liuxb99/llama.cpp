# tools/wl-driver (E-08): WeightLab R9 JSON-pipe driver.
add_executable(wl-driver wl_driver.cpp)
target_compile_features(wl-driver PRIVATE cxx_std_17)
target_link_libraries(wl-driver PRIVATE llama nlohmann)
# R11 W1 (D-03/P0-2): llama-common provides common_chat_templates_* (Jinja2
# chat-template rendering from the GGUF's embedded template). Its PUBLIC
# include dir (common/) exposes chat.h to this target.
target_link_libraries(wl-driver PRIVATE llama-common)
# R10 G-A1-3 fix: ggml-backend-impl.h (internal) for struct ggml_backend_buffer.
target_include_directories(wl-driver PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src)

# R10 G-A1-1: JSONL op fuzzer for wl-driver (host-only; nlohmann json only).
add_executable(drvfuzz drvfuzz.cpp)
target_compile_features(drvfuzz PRIVATE cxx_std_17)
target_link_libraries(drvfuzz PRIVATE nlohmann)
# R10 WL9-21: deterministic build identity. Build scripts pass
# -DWL_DRIVER_GIT_SHA=<commit>; CMake records the toolchain/option flags.
if (DEFINED WL_DRIVER_GIT_SHA AND NOT WL_DRIVER_GIT_SHA STREQUAL "")
    set(WL_DRIVER_SHA "${WL_DRIVER_GIT_SHA}")
else()
    set(WL_DRIVER_SHA "unknown")
endif()
# Quote the whole definition + escape inner quotes: an unquoted argument
# with ';' inside splits into separate -D flags (CMake list semantics).
target_compile_definitions(wl-driver PRIVATE
    "WL_DRIVER_GIT_SHA=\"${WL_DRIVER_SHA}\""
    "WL_DRIVER_BUILD_FLAGS=\"build=${CMAKE_BUILD_TYPE},cxx=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION},cuda=${GGML_CUDA},repack=${GGML_CPU_REPACK}\"")
if (WIN32)
    target_link_libraries(wl-driver PRIVATE ws2_32 bcrypt psapi) # R10 G-A3-5: GetProcessMemoryInfo
endif()

# R10 G-A1-3 environment hardening: wl-driver and drvfuzz import the MSYS2
# runtime DLLs (libgcc/libstdc++/winpthread). Background/CI launches can carry
# a PATH without the toolchain bin directory, and the loader then fails with
# 0xC0000022 at process start before main() runs. Copy the three DLLs next to
# each executable at build time so the exe-directory search resolves them
# regardless of the launching process's PATH.
if (WIN32 AND MINGW)
    get_filename_component(_WL_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(_wl_tgt IN ITEMS wl-driver drvfuzz)
        foreach(_wl_dll IN ITEMS libgcc_s_seh-1.dll libstdc++-6.dll libwinpthread-1.dll)
            add_custom_command(TARGET ${_wl_tgt} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${_WL_BIN_DIR}/${_wl_dll}"
                        "$<TARGET_FILE_DIR:${_wl_tgt}>/${_wl_dll}"
                VERBATIM)
        endforeach()
    endforeach()
endif()