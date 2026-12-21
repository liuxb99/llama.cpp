# tools/wl-driver (E-08): WeightLab R9 JSON-pipe driver.
add_executable(wl-driver wl_driver.cpp)
target_compile_features(wl-driver PRIVATE cxx_std_17)
target_link_libraries(wl-driver PRIVATE llama nlohmann)
# R10 WL9-21: deterministic build identity. Build scripts pass
# -DWL_DRIVER_GIT_SHA=<commit>; CMake records the toolchain/option flags.
if (DEFINED WL_DRIVER_GIT_SHA AND NOT WL_DRIVER_GIT_SHA STREQUAL "")
    target_compile_definitions(wl-driver PRIVATE WL_DRIVER_GIT_SHA="${WL_DRIVER_GIT_SHA}")
else()
    target_compile_definitions(wl-driver PRIVATE WL_DRIVER_GIT_SHA="unknown")
endif()
target_compile_definitions(wl-driver PRIVATE
    WL_DRIVER_BUILD_FLAGS="build=${CMAKE_BUILD_TYPE};cxx=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION};cuda=${GGML_CUDA};repack=${GGML_CPU_REPACK}")
if (WIN32)
    target_link_libraries(wl-driver PRIVATE ws2_32 bcrypt)
endif()