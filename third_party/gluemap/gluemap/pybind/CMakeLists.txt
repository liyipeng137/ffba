# setup PYTHON_EXECUTABLE
cmake_minimum_required(VERSION 3.18)

project(pygluemap)
cmake_policy(SET CMP0057 NEW)  # Fix IN_LIST handling

set(CMAKE_BUILD_TYPE Release)
option(GLUEMAP_WITH_CERES "Build the legacy GlueMap Ceres bindings" OFF)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
message(STATUS "Python_EXECUTABLE: " ${Python_EXECUTABLE})

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(pygluemap MODULE "bindings.cc" "track_selection.cc")
target_compile_features(pygluemap PRIVATE cxx_std_17)

if (GLUEMAP_WITH_CERES)
    find_package(Eigen3 REQUIRED)
    find_package(Ceres REQUIRED)
    find_package(Boost REQUIRED)
    find_package(OpenMP REQUIRED)

    target_sources(pygluemap PRIVATE ceres_bindings.cc)
    target_compile_definitions(pygluemap PRIVATE GLUEMAP_WITH_CERES)
    target_include_directories(pygluemap PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
    target_link_libraries(pygluemap PRIVATE Eigen3::Eigen Ceres::ceres Boost::headers)
    if (TARGET Ceres::ceres_cuda_kernels)
        target_compile_definitions(pygluemap PRIVATE CERES_HAS_CUDA)
        message(STATUS "Ceres CUDA support: TRUE")
    else()
        message(STATUS "Ceres CUDA support: FALSE")
    endif()

    # Load the linked Ceres and compiler runtime from the build environment.
    set_target_properties(pygluemap PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
endif()

# Install the native module at the top of site-packages.
install(TARGETS pygluemap DESTINATION .)
