cmake_minimum_required(VERSION 3.20)
project(AxiomChess VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive-)
    add_compile_options($<$<CONFIG:Release>:/O2> $<$<CONFIG:Release>:/Oi> $<$<CONFIG:Release>:/Ot>)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    add_compile_options($<$<CONFIG:Release>:-O3>)
endif()

set(AXIOM_ONNXRUNTIME_DIR "" CACHE PATH "Optional path to ONNX Runtime SDK directory")

add_library(nnue_probe STATIC
    third_party/nnue-probe/nnue-probe-master/src/nnue.cpp
    third_party/nnue-probe/nnue-probe-master/src/misc.cpp
)
target_compile_definitions(nnue_probe PUBLIC NNUE_STATIC)
target_include_directories(nnue_probe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nnue-probe/nnue-probe-master/src)

add_library(miniz STATIC third_party/miniz/miniz.c)
target_include_directories(miniz PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz)

add_library(fathom STATIC third_party/fathom/tbprobe.c)
set_target_properties(fathom PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_include_directories(fathom PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/fathom)
if(MSVC)
    target_compile_options(fathom PRIVATE /W0 /experimental:c11atomics)
else()
    target_compile_options(fathom PRIVATE -w)
endif()

set(CUDA_TOOLKIT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.5")
if(EXISTS "${CUDA_TOOLKIT_DIR}/bin/nvcc.exe")
    set(AXIOM_HAS_NATIVE_CUDA TRUE)
    set(CUDA_PB_OBJ "${CMAKE_CURRENT_BINARY_DIR}/cuda_pb_backend.obj")
    add_custom_command(
        OUTPUT "${CUDA_PB_OBJ}"
        COMMAND "${CUDA_TOOLKIT_DIR}/bin/nvcc.exe"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_pb_backend.cu"
            -o "${CUDA_PB_OBJ}"
            -O3 -std=c++20 -arch=native
            -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
            -I "${CUDA_TOOLKIT_DIR}/include"
            -Xcompiler "/MD /O2 /EHsc"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_pb_backend.cu"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_pb_backend.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/src/pb_loader.hpp"
        COMMENT "Compiling CUDA FP16 backend with nvcc"
    )
    add_custom_target(cuda_pb_obj DEPENDS "${CUDA_PB_OBJ}")
endif()

add_library(axiom_core STATIC
    src/bitboard.cpp
    src/zobrist.cpp
    src/position.cpp
    src/movegen.cpp
    src/perft.cpp
    src/tactical.cpp
    src/lc0_encoder.cpp
    src/pb_loader.cpp
    src/neural_backend.cpp
    src/nn_cache.cpp
    src/mcts.cpp
    src/root_tactics.cpp
    src/syzygy.cpp
    src/search.cpp
    src/uci.cpp
)

target_include_directories(axiom_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(axiom_core PUBLIC nnue_probe miniz fathom)

if(AXIOM_HAS_NATIVE_CUDA)
    add_dependencies(axiom_core cuda_pb_obj)
    target_compile_definitions(axiom_core PUBLIC AXIOM_USE_NATIVE_CUDA)
    target_link_libraries(axiom_core PUBLIC
        "${CUDA_PB_OBJ}"
        "${CUDA_TOOLKIT_DIR}/lib/x64/cublas.lib"
        "${CUDA_TOOLKIT_DIR}/lib/x64/cudart.lib"
    )
endif()

if(NOT AXIOM_ONNXRUNTIME_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/buildTransitive/native/include/onnxruntime_cxx_api.h")
    set(AXIOM_ORT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/buildTransitive/native/include")
    set(AXIOM_ORT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/runtimes/win-x64/native/onnxruntime.lib")
    set(AXIOM_ORT_DLL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/runtimes/win-x64/native/onnxruntime.dll")
elseif(NOT AXIOM_ONNXRUNTIME_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_dml/build/native/include/onnxruntime_cxx_api.h")
    set(AXIOM_ORT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/buildTransitive/native/include")
    set(AXIOM_ORT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/runtimes/win-x64/native/onnxruntime.lib")
    set(AXIOM_ORT_DLL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu_cu12/runtimes/win-x64/native/onnxruntime.dll")
elseif(NOT AXIOM_ONNXRUNTIME_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_dml/build/native/include/onnxruntime_cxx_api.h")
    set(AXIOM_ORT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_dml/build/native/include")
    set(AXIOM_ORT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_dml/runtimes/win-x64/native/onnxruntime.lib")
    set(AXIOM_ORT_DLL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_dml/runtimes/win-x64/native/onnxruntime.dll")
    set(AXIOM_HAS_DML TRUE)
elseif(NOT AXIOM_ONNXRUNTIME_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu/buildTransitive/native/include/onnxruntime_cxx_api.h")
    set(AXIOM_ORT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu/buildTransitive/native/include")
    set(AXIOM_ORT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu/runtimes/win-x64/native/onnxruntime.lib")
    set(AXIOM_ORT_DLL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_gpu/runtimes/win-x64/native/onnxruntime.dll")
elseif(NOT AXIOM_ONNXRUNTIME_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/build/native/include/onnxruntime_cxx_api.h")
    set(AXIOM_ORT_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/build/native/include")
    set(AXIOM_ORT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/runtimes/win-x64/native/onnxruntime.lib")
    set(AXIOM_ORT_DLL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/runtimes/win-x64/native/onnxruntime.dll")
elseif(AXIOM_ONNXRUNTIME_DIR)
    set(AXIOM_ORT_INCLUDE "${AXIOM_ONNXRUNTIME_DIR}/include")
    set(AXIOM_ORT_LIB "${AXIOM_ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
    set(AXIOM_ORT_DLL "${AXIOM_ONNXRUNTIME_DIR}/lib/onnxruntime.dll")
endif()

if(AXIOM_ORT_INCLUDE AND EXISTS "${AXIOM_ORT_LIB}")
    target_compile_definitions(axiom_core PUBLIC AXIOM_USE_ONNXRUNTIME AXIOM_AUTO_CONVERT_ONNX)
    if(AXIOM_HAS_DML)
        target_compile_definitions(axiom_core PUBLIC AXIOM_USE_DIRECTML)
    endif()
    target_include_directories(axiom_core PUBLIC "${AXIOM_ORT_INCLUDE}")
    target_link_libraries(axiom_core PUBLIC "${AXIOM_ORT_LIB}")
endif()

add_executable(AxiomChess src/main.cpp)
target_link_libraries(AxiomChess PRIVATE axiom_core)

enable_testing()
add_executable(perft_test tests/perft_test.cpp)
target_link_libraries(perft_test PRIVATE axiom_core)
add_test(NAME PerftSuite COMMAND perft_test)

add_executable(tactical_test tests/tactical_test.cpp)
target_link_libraries(tactical_test PRIVATE axiom_core)
add_test(NAME TacticalSuite COMMAND tactical_test)

add_executable(mcts_test tests/mcts_test.cpp)
target_link_libraries(mcts_test PRIVATE axiom_core)
add_test(NAME MctsSuite COMMAND mcts_test)
