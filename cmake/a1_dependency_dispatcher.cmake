# Copyright (c) PyPTO Contributors.
# SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
set(A1_DEPENDENCY_RUNTIME "${RUNTIME_ROOT}/src/a1/runtime/host_build_graph/runtime")
set(A1_DEPENDENCY_HCC "${ASCEND_HOME_PATH}/tools/hcc/bin/aarch64-target-linux-gnu-g++")
if(NOT EXISTS "${A1_DEPENDENCY_HCC}")
    message(FATAL_ERROR "A1 dependency dispatcher requires the CANN AICPU compiler")
endif()
set(A1_DEPENDENCY_INNER "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/liba1_dependency_aicpu.so")
set(A1_DEPENDENCY_BOOTSTRAP "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/liba1_dependency_dispatcher.so")
add_custom_command(OUTPUT "${A1_DEPENDENCY_INNER}"
    COMMAND "${A1_DEPENDENCY_HCC}" -shared -fPIC -std=c++17 -O2
        "-I${A1_DEPENDENCY_RUNTIME}"
        "${RUNTIME_ROOT}/src/a1/platform/onboard/aicpu/dependency_dispatcher.cpp"
        -o "${A1_DEPENDENCY_INNER}"
    DEPENDS "${RUNTIME_ROOT}/src/a1/platform/onboard/aicpu/dependency_dispatcher.cpp"
        "${A1_DEPENDENCY_RUNTIME}/dependency_scheduler.h"
        "${A1_DEPENDENCY_RUNTIME}/dependency_mailbox.h"
        "${A1_DEPENDENCY_RUNTIME}/mailbox_dispatcher.h"
    VERBATIM)
add_custom_command(OUTPUT "${A1_DEPENDENCY_BOOTSTRAP}"
    COMMAND "${A1_DEPENDENCY_HCC}" -shared -fPIC -std=c++17 -O2
        "-I${RUNTIME_ROOT}/src/common"
        "${RUNTIME_ROOT}/src/common/aicpu_loader/device/aicpu_dispatcher.cpp"
        -ldl -o "${A1_DEPENDENCY_BOOTSTRAP}"
    DEPENDS "${RUNTIME_ROOT}/src/common/aicpu_loader/device/aicpu_dispatcher.cpp"
        "${RUNTIME_ROOT}/src/common/aicpu_loader/device/aicpu_dispatcher.h"
        "${RUNTIME_ROOT}/src/common/utils/elf_build_id.h"
    VERBATIM)
add_custom_target(a1_dependency_dispatcher ALL
    DEPENDS "${A1_DEPENDENCY_INNER}" "${A1_DEPENDENCY_BOOTSTRAP}")

set(A1_PER_CORE_RUNTIME "${RUNTIME_ROOT}/src/a1/runtime/per_core/runtime")
set(A1_PER_CORE_INNER "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/liba1_per_core_aicpu.so")
target_include_directories(host_runtime PRIVATE "${A1_DEPENDENCY_RUNTIME}" "${A1_PER_CORE_RUNTIME}")
add_custom_command(OUTPUT "${A1_PER_CORE_INNER}"
    COMMAND "${A1_DEPENDENCY_HCC}" -shared -fPIC -std=c++17 -O2 -Wall -Wextra -Werror
        "-I${A1_DEPENDENCY_RUNTIME}" "-I${A1_PER_CORE_RUNTIME}"
        "${A1_PER_CORE_RUNTIME}/aicpu_dispatcher.cpp" -o "${A1_PER_CORE_INNER}"
    DEPENDS "${A1_PER_CORE_RUNTIME}/aicpu_dispatcher.cpp"
        "${A1_PER_CORE_RUNTIME}/core_task_aicpu_io.h"
        "${A1_PER_CORE_RUNTIME}/core_task_dag_dispatcher.h"
        "${A1_PER_CORE_RUNTIME}/chip_swimlane_aicpu.h"
        "${A1_PER_CORE_RUNTIME}/chip_swimlane_wire.h"
        "${A1_PER_CORE_RUNTIME}/core_task_dag_wire.h"
        "${A1_PER_CORE_RUNTIME}/core_task_master.h"
        "${A1_PER_CORE_RUNTIME}/core_task_wire.h"
        "${A1_PER_CORE_RUNTIME}/core_task_slots.h"
        "${A1_DEPENDENCY_RUNTIME}/dependency_scheduler.h"
    VERBATIM)
add_custom_target(a1_per_core_dispatcher ALL DEPENDS "${A1_PER_CORE_INNER}")
