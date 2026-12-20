# tools/wl-driver (E-08): WeightLab R9 JSON-pipe driver.
add_executable(wl-driver wl_driver.cpp)
target_compile_features(wl-driver PRIVATE cxx_std_17)
target_link_libraries(wl-driver PRIVATE llama nlohmann)
if (WIN32)
    target_link_libraries(wl-driver PRIVATE ws2_32 bcrypt)
endif()