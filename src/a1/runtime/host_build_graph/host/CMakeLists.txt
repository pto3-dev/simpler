# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
cmake_minimum_required(VERSION 3.16)
project(a1_host_build_graph_runtime LANGUAGES CXX)
get_filename_component(RUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
if(NOT ASCEND_HOME_PATH)
    message(FATAL_ERROR "Pass -DASCEND_HOME_PATH=<CANN toolkit>")
endif()
include("${RUNTIME_ROOT}/cmake/host_log_sources.cmake")
add_library(host_runtime SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/../../static_graph/host/runtime_c_api.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../static_graph/host/peer_window.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../static_graph/host/unsupported.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../static_graph/host/native_tensor_adapter.cpp"
    "${RUNTIME_ROOT}/src/common/aicpu_loader/host/load_aicpu_op.cpp"
    ${SIMPLER_HOST_LOG_SOURCES}
    "${RUNTIME_ROOT}/src/common/host_build_graph/host/tensormap.cpp"
    "${RUNTIME_ROOT}/src/common/task_interface/assert_compat.cpp"
    "${RUNTIME_ROOT}/src/common/platform/shared/host/device_fault_monitor_binding.cpp")
target_compile_features(host_runtime PRIVATE cxx_std_17)
target_compile_options(host_runtime PRIVATE -Wall -Wextra -fno-gnu-unique)
target_include_directories(host_runtime PRIVATE
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime/runtime"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc"
    "${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/runtime"
    "${RUNTIME_ROOT}/src/common/host_build_graph/host/orchestration"
    "${RUNTIME_ROOT}/src/common/host_build_graph"
    "${RUNTIME_ROOT}/src/common"
    "${RUNTIME_ROOT}/src/common/task_interface"
    "${RUNTIME_ROOT}/src/common/worker"
    "${RUNTIME_ROOT}/src/common/platform/include"
    "${RUNTIME_ROOT}/src/common/platform/include/common"
    "${RUNTIME_ROOT}/src/common/platform/include/host"
    "${RUNTIME_ROOT}/src/common/log/include")
target_link_directories(host_runtime PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(host_runtime PRIVATE ascendcl runtime dl pthread)

include("${RUNTIME_ROOT}/cmake/a1_dependency_dispatcher.cmake")
