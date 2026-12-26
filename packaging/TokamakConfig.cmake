# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Copyright (c) 2026 BSODsystem32
#
# TokamakConfig.cmake -- CMake package configuration for the Tokamak Pure-C SDK
#
# Usage:
#   find_package(Tokamak REQUIRED)
#   target_link_libraries(my_app PRIVATE Tokamak::tokamak)
#
# Optional variables:
#   TOKAMAK_USE_STATIC_LIBS  Set to ON to prefer the static library (libtkm.a / tkm_static.lib)
#                            for Tokamak::tokamak. Explicit targets Tokamak::tokamak_shared and
#                            Tokamak::tokamak_static are also provided when available.

include(CMakeFindDependencyMacro)
include(FindPackageHandleStandardArgs)

# Locate SDK root from either:
#   <prefix>/lib/cmake/Tokamak/TokamakConfig.cmake  (make install / standard CMake layout)
#   <prefix>/share/cmake/Tokamak/TokamakConfig.cmake
#   <sdk_root>/cmake/TokamakConfig.cmake            (unpacked release SDK archive)
set(_tokamak_candidates
    "${CMAKE_CURRENT_LIST_DIR}/../../.."
    "${CMAKE_CURRENT_LIST_DIR}/.."
    "${CMAKE_CURRENT_LIST_DIR}"
)

set(_tokamak_root "")
foreach(_cand IN LISTS _tokamak_candidates)
    get_filename_component(_abs "${_cand}" ABSOLUTE)
    if(EXISTS "${_abs}/include/tkm.h")
        set(_tokamak_root "${_abs}")
        break()
    endif()
endforeach()

find_path(TOKAMAK_INCLUDE_DIR
    NAMES tkm.h
    HINTS "${_tokamak_root}/include"
    NO_DEFAULT_PATH
)

if(WIN32)
    find_library(TOKAMAK_SHARED_LIBRARY
        NAMES tkm
        HINTS "${_tokamak_root}/lib" "${_tokamak_root}"
        NO_DEFAULT_PATH
    )
    find_file(TOKAMAK_SHARED_DLL
        NAMES tkm.dll
        HINTS "${_tokamak_root}/bin" "${_tokamak_root}/lib" "${_tokamak_root}"
        NO_DEFAULT_PATH
    )
    find_library(TOKAMAK_STATIC_LIBRARY
        NAMES tkm_static
        HINTS "${_tokamak_root}/lib" "${_tokamak_root}"
        NO_DEFAULT_PATH
    )
else()
    find_library(TOKAMAK_SHARED_LIBRARY
        NAMES libtkm.so tkm
        HINTS "${_tokamak_root}/lib" "${_tokamak_root}"
        NO_DEFAULT_PATH
    )
    find_library(TOKAMAK_STATIC_LIBRARY
        NAMES libtkm.a
        HINTS "${_tokamak_root}/lib" "${_tokamak_root}"
        NO_DEFAULT_PATH
    )
endif()

# Extract TKM_VERSION_STR from include/tkm.h so version never drifts
set(Tokamak_VERSION "")
if(TOKAMAK_INCLUDE_DIR AND EXISTS "${TOKAMAK_INCLUDE_DIR}/tkm.h")
    file(STRINGS "${TOKAMAK_INCLUDE_DIR}/tkm.h" _tkm_ver_line
        REGEX "^#define[ \t]+TKM_VERSION_STR[ \t]+\"[^\"]+\""
    )
    if(_tkm_ver_line MATCHES "\"([0-9]+\\.[0-9]+\\.[0-9]+[^\"]*)\"")
        set(Tokamak_VERSION "${CMAKE_MATCH_1}")
    endif()
endif()

find_dependency(CUDAToolkit)

set(_tokamak_any_lib "")
if(TOKAMAK_SHARED_LIBRARY)
    set(_tokamak_any_lib "${TOKAMAK_SHARED_LIBRARY}")
elseif(TOKAMAK_STATIC_LIBRARY)
    set(_tokamak_any_lib "${TOKAMAK_STATIC_LIBRARY}")
endif()

find_package_handle_standard_args(Tokamak
    REQUIRED_VARS TOKAMAK_INCLUDE_DIR _tokamak_any_lib
    VERSION_VAR Tokamak_VERSION
)

if(Tokamak_FOUND)
    if(TOKAMAK_SHARED_LIBRARY AND NOT TARGET Tokamak::tokamak_shared)
        add_library(Tokamak::tokamak_shared SHARED IMPORTED GLOBAL)
        set_target_properties(Tokamak::tokamak_shared PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${TOKAMAK_INCLUDE_DIR}"
        )
        if(WIN32)
            set_target_properties(Tokamak::tokamak_shared PROPERTIES
                IMPORTED_IMPLIB "${TOKAMAK_SHARED_LIBRARY}"
                INTERFACE_COMPILE_DEFINITIONS "TKM_USE_DLL"
            )
            if(TOKAMAK_SHARED_DLL)
                set_target_properties(Tokamak::tokamak_shared PROPERTIES
                    IMPORTED_LOCATION "${TOKAMAK_SHARED_DLL}"
                )
            endif()
        else()
            set_target_properties(Tokamak::tokamak_shared PROPERTIES
                IMPORTED_LOCATION "${TOKAMAK_SHARED_LIBRARY}"
            )
        endif()
    endif()

    if(TOKAMAK_STATIC_LIBRARY AND NOT TARGET Tokamak::tokamak_static)
        add_library(Tokamak::tokamak_static STATIC IMPORTED GLOBAL)
        set_target_properties(Tokamak::tokamak_static PROPERTIES
            IMPORTED_LOCATION "${TOKAMAK_STATIC_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${TOKAMAK_INCLUDE_DIR}"
        )
        set(_tokamak_static_deps
            CUDA::cudart
            CUDA::nvrtc
            CUDA::cublas
            CUDA::cublasLt
            CUDA::cuda_driver
        )
        if(UNIX)
            list(APPEND _tokamak_static_deps dl pthread m stdc++)
        endif()
        set_target_properties(Tokamak::tokamak_static PROPERTIES
            INTERFACE_LINK_LIBRARIES "${_tokamak_static_deps}"
        )
        unset(_tokamak_static_deps)
    endif()

    if(NOT TARGET Tokamak::tokamak)
        if(TOKAMAK_USE_STATIC_LIBS AND TARGET Tokamak::tokamak_static)
            add_library(Tokamak::tokamak ALIAS Tokamak::tokamak_static)
        elseif(TARGET Tokamak::tokamak_shared)
            add_library(Tokamak::tokamak ALIAS Tokamak::tokamak_shared)
        elseif(TARGET Tokamak::tokamak_static)
            add_library(Tokamak::tokamak ALIAS Tokamak::tokamak_static)
        endif()
    endif()
endif()

unset(_tokamak_candidates)
unset(_tokamak_root)
unset(_tokamak_any_lib)
unset(_tkm_ver_line)
