# SageAttention 2.2.0 编译失败

2026-12-07 08:16:27（北京时间），编译进程退出码为 1。隔离的 CUDA 12.8 头文件 `crt/math_functions.h` 对 `sinpi`、`cospi` 及其单精度版本的异常说明不一致。日志中的 SM80、SM89 和融合扩展均出现此错误。本批未运行 SageAttention 2 推理，随即在原环境启动种子 2027 的四组复核。

以下保留完整编译输出，清除了行尾空格。原始日志见远端批次的 `logs/compile.log`。

~~~text
/home/shinku/projects/video-inference-course/.venv/bin/python setup.py build_ext --inplace egg_info
exit=1
Target compute capabilities: {'8.9'}
running build_ext
W1207 08:11:23.423000 647733 torch/utils/cpp_extension.py:517] There are no c++ version bounds defined for CUDA version 12.8
building 'sageattention._qattn_sm80' extension
[1/2] c++ -MMD -MF /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/pybind_sm80.o.d -pthread -Wno-unused-result -Wsign-compare -Wunreachable-code -DNDEBUG -g -fwrapv -O3 -Wall -O3 -fstack-protector -fstack-clash-protection -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2 -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer -fPIC -fPIC -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/pybind_sm80.cpp -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/pybind_sm80.o -g -O3 -fopenmp -lgomp -std=c++17 -DENABLE_BF16 -g0 -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm80
[2/2] /data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/qk_int_sv_f16_cuda_sm80.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f16_cuda_sm80.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/qk_int_sv_f16_cuda_sm80.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm80
FAILED: /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/qk_int_sv_f16_cuda_sm80.o
/data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/qk_int_sv_f16_cuda_sm80.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f16_cuda_sm80.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm80/csrc/qattn/qk_int_sv_f16_cuda_sm80.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm80
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f16_cuda_sm80.cu:17:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f16_cuda_sm80.cu:17:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
ptxas info    : 11 bytes gmem, 88 bytes cmem[4]
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 586.265 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 356.189 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 387.811 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 394.035 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 345.522 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 408.732 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 368.326 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 354.382 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 423.452 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 379.296 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 393.515 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 364.856 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 416.102 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 399.774 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 417.186 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 365.953 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 203 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 189.396 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 203 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 182.710 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 196 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 187.098 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 196 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 185.897 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 223 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 196.201 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 223 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 205.232 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 229 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 197.210 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 229 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 189.861 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 198 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 212.930 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 198 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 246.160 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 188 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 246.546 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 188 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 248.269 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 203 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 218.233 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 203 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 192.736 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 194 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 209.705 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb1EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 194 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 200.079 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 182 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 152.188 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 182 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 153.870 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 189 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 152.499 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 189 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 161.117 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 184 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 155.770 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 184 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 156.358 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 178 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 159.374 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 178 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 153.589 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 190 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 161.964 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 190 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 156.599 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 182 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 163.359 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 182 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 160.253 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 184 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 160.743 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 184 registers, used 1 barriers, 480 bytes cmem[0]
ptxas info    : Compile time = 155.225 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 180 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 158.240 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj16ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 180 registers, used 1 barriers, 16 bytes cumulative stack size, 480 bytes cmem[0]
ptxas info    : Compile time = 170.414 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 193.508 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 189.485 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 194.606 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 178.401 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 173.618 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 170.228 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 186.077 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 189.089 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 222.039 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 214.027 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 203.996 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 204.915 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 249 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 210.704 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 249 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 210.664 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 217.071 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 224.146 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 248 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 381.768 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 248 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 335.189 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 341.941 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 349.557 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 324.803 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 298.839 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 347.494 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 350.691 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 388.345 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 351.263 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 377.638 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 352.781 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 248 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 361.897 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 248 registers, used 1 barriers, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 335.858 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 378.462 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 250 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 366.604 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 215 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 185.819 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 192 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 175.012 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 194 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 184.673 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 192 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 183.434 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 223 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 184.746 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 223 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 171.850 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 224 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 186.143 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 224 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 181.143 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 196 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 198.435 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 196 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 191.929 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 188 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 203.435 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 188 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 195.654 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 203 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 202.297 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 203 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 201.535 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS6_PS2_PT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 194 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 212.891 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2E6__halfLb0ES2_L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 194 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 196.735 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    40 bytes stack frame, 32 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 40 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 368.384 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    40 bytes stack frame, 32 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 40 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 357.786 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 32 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 360.063 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 32 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 362.684 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 28 bytes spill stores, 32 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 358.568 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 28 bytes spill stores, 32 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 362.231 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 36 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 355.405 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 36 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 358.275 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    88 bytes stack frame, 80 bytes spill stores, 88 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 88 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 378.616 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    88 bytes stack frame, 80 bytes spill stores, 88 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 88 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 377.912 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 64 bytes spill stores, 72 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 391.803 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 64 bytes spill stores, 72 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 406.071 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 72 bytes spill stores, 76 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 416.504 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 72 bytes spill stores, 76 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 423.420 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    112 bytes stack frame, 80 bytes spill stores, 76 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 112 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 429.094 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    112 bytes stack frame, 80 bytes spill stores, 76 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 112 bytes cumulative stack size, 480 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compile time = 447.650 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 234 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 218.377 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 234 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 208.834 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 232 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 212.331 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 232 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 207.887 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 232 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 195.995 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 232 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 193.744 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 235 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 198.800 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode0ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 235 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 198.689 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 204.492 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 206.539 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 234 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 212.615 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 234 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 211.171 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 206.465 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb0ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 204.664 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_P6__halfPT9_PfSA_SA_S9_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 211.183 ms
ptxas info    : Compiling entry function '_Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z25qk_int_sv_f16_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit0EL8MaskMode1ELb1ELb0EEvPaS5_PS2_PT9_PfS9_S9_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 236 registers, used 1 barriers, 32 bytes cumulative stack size, 480 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 207.804 ms
In file included from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5978,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/common_functions.h:303,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/host_runtime.h:285,
                 from /data/vae-sage2-20261207/tmp/tmpxft_0009e258_00000000-6_qk_int_sv_f16_cuda_sm80.cudafe1.stub.c:8,
                 from tmpxft_0009e258_00000000-6_qk_int_sv_f16_cuda_sm80.cudafe1.stub.c:1:
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5990:1: error: declaration of ‘double sinpi(double)’ has a different exception specifier
 5990 | __func__(double sinpi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2556:15: note: from previous declaration ‘double sinpi(double) noexcept’
 2556 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5992:1: error: declaration of ‘double cospi(double)’ has a different exception specifier
 5992 | __func__(double cospi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2601:15: note: from previous declaration ‘double cospi(double) noexcept’
 2601 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6010:1: error: declaration of ‘float sinpif(float)’ has a different exception specifier
 6010 | __func__(float sinpif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2579:14: note: from previous declaration ‘float sinpif(float) noexcept’
 2579 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x) noexcept (true);
      |              ^~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6012:1: error: declaration of ‘float cospif(float)’ has a different exception specifier
 6012 | __func__(float cospif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2623:14: note: from previous declaration ‘float cospif(float) noexcept’
 2623 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x) noexcept (true);
      |              ^~~~~~
ninja: build stopped: subcommand failed.
building 'sageattention._qattn_sm89' extension
[1/8] c++ -MMD -MF /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/pybind_sm89.o.d -pthread -Wno-unused-result -Wsign-compare -Wunreachable-code -DNDEBUG -g -fwrapv -O3 -Wall -O3 -fstack-protector -fstack-clash-protection -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2 -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer -fPIC -fPIC -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/pybind_sm89.cpp -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/pybind_sm89.o -g -O3 -fopenmp -lgomp -std=c++17 -DENABLE_BF16 -g0 -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
[2/8] /data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
FAILED: /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.o
/data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:17,
                 from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cu:2:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:17,
                 from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cu:2:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
ptxas info    : 11 bytes gmem, 88 bytes cmem[4]
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    88 bytes stack frame, 156 bytes spill stores, 148 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 88 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 517.876 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    88 bytes stack frame, 156 bytes spill stores, 148 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 88 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 523.329 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 96 bytes spill stores, 92 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 457.828 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 96 bytes spill stores, 92 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 455.852 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 32 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 16 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 500.222 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 32 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 16 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 441.453 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 32 bytes spill stores, 20 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 440.313 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 32 bytes spill stores, 20 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 396.229 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    64 bytes stack frame, 84 bytes spill stores, 76 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 64 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 354.994 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    64 bytes stack frame, 84 bytes spill stores, 76 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 64 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 353.840 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 92 bytes spill stores, 88 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 449.814 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 92 bytes spill stores, 88 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 474.656 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 176 bytes spill stores, 164 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 378.552 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 176 bytes spill stores, 164 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 385.018 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    112 bytes stack frame, 136 bytes spill stores, 128 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 112 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 468.434 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    112 bytes stack frame, 136 bytes spill stores, 128 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 112 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 458.912 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 191.851 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 164.815 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 173.595 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 167.699 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 249 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 161.662 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 249 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 167.942 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 174.579 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 254 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 187.539 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 196.979 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 193.062 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 195.522 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 191.763 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 253 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 216.588 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 253 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 189.044 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 192.820 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 196.353 ms
In file included from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5978,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/common_functions.h:303,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/host_runtime.h:285,
                 from /data/vae-sage2-20261207/tmp/tmpxft_0009e5d1_00000000-6_sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cudafe1.stub.c:8,
                 from tmpxft_0009e5d1_00000000-6_sm89_qk_int8_sv_f8_accum_f16_attn_inst_buf.cudafe1.stub.c:1:
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5990:1: error: declaration of ‘double sinpi(double)’ has a different exception specifier
 5990 | __func__(double sinpi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2556:15: note: from previous declaration ‘double sinpi(double) noexcept’
 2556 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5992:1: error: declaration of ‘double cospi(double)’ has a different exception specifier
 5992 | __func__(double cospi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2601:15: note: from previous declaration ‘double cospi(double) noexcept’
 2601 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6010:1: error: declaration of ‘float sinpif(float)’ has a different exception specifier
 6010 | __func__(float sinpif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2579:14: note: from previous declaration ‘float sinpif(float) noexcept’
 2579 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x) noexcept (true);
      |              ^~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6012:1: error: declaration of ‘float cospif(float)’ has a different exception specifier
 6012 | __func__(float cospif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2623:14: note: from previous declaration ‘float cospif(float) noexcept’
 2623 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x) noexcept (true);
      |              ^~~~~~
[3/8] /data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
FAILED: /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.o
/data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:17,
                 from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu:2:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:17,
                 from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cu:2:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
ptxas info    : 11 bytes gmem, 88 bytes cmem[4]
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    56 bytes stack frame, 72 bytes spill stores, 56 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 56 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 540.000 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    56 bytes stack frame, 72 bytes spill stores, 56 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 56 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 459.400 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 80 bytes spill stores, 68 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 470.082 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 80 bytes spill stores, 68 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 443.285 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 16 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 428.818 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    16 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 16 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 454.033 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 32 bytes spill stores, 28 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 468.327 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 32 bytes spill stores, 28 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 465.695 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 176 bytes spill stores, 168 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 429.149 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 176 bytes spill stores, 168 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 401.757 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 92 bytes spill stores, 88 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 473.387 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    96 bytes stack frame, 92 bytes spill stores, 88 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 96 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 473.410 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    64 bytes stack frame, 80 bytes spill stores, 68 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 64 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 380.220 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    64 bytes stack frame, 80 bytes spill stores, 68 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 64 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 378.938 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 60 bytes spill stores, 48 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 472.837 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 60 bytes spill stores, 48 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 464.239 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 251 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 177.894 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 251 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 179.947 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 188.998 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 191.412 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 186.054 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 184.424 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 190.464 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 252 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 186.400 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 204.725 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 198.823 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 253 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 204.317 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 253 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 210.014 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 203.146 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 197.722 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 202.781 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb1E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb1ELb0ELb1EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 201.579 ms
In file included from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5978,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/common_functions.h:303,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/host_runtime.h:285,
                 from /data/vae-sage2-20261207/tmp/tmpxft_0009e5d2_00000000-6_sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cudafe1.stub.c:8,
                 from tmpxft_0009e5d2_00000000-6_sm89_qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf.cudafe1.stub.c:1:
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5990:1: error: declaration of ‘double sinpi(double)’ has a different exception specifier
 5990 | __func__(double sinpi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2556:15: note: from previous declaration ‘double sinpi(double) noexcept’
 2556 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5992:1: error: declaration of ‘double cospi(double)’ has a different exception specifier
 5992 | __func__(double cospi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2601:15: note: from previous declaration ‘double cospi(double) noexcept’
 2601 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6010:1: error: declaration of ‘float sinpif(float)’ has a different exception specifier
 6010 | __func__(float sinpif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2579:14: note: from previous declaration ‘float sinpif(float) noexcept’
 2579 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x) noexcept (true);
      |              ^~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6012:1: error: declaration of ‘float cospif(float)’ has a different exception specifier
 6012 | __func__(float cospif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2623:14: note: from previous declaration ‘float cospif(float) noexcept’
 2623 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x) noexcept (true);
      |              ^~~~~~
[4/8] /data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
FAILED: /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.o
/data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._qattn_sm89/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_qattn_sm89
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:17,
                 from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.cu:2:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:17,
                 from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_attn.cu:2:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/qattn/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
ptxas info    : 11 bytes gmem, 88 bytes cmem[4]
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 8 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 335.012 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 8 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 300.718 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 378.321 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 374.959 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 8 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 369.105 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 8 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 375.069 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 378.090 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 367.394 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 44 bytes spill stores, 44 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 321.500 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    48 bytes stack frame, 44 bytes spill stores, 44 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 48 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 336.199 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 44 bytes spill stores, 44 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 407.951 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    80 bytes stack frame, 44 bytes spill stores, 44 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 80 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 421.683 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    40 bytes stack frame, 40 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 40 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 388.083 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    40 bytes stack frame, 40 bytes spill stores, 40 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 40 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 358.369 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    64 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 64 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 427.460 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj128EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    64 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 64 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 391.686 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 237 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 164.328 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 237 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 155.683 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 230 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 161.592 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 230 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 157.861 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 235 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 156.906 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 235 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 157.773 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 230 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 166.023 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode0ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 230 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 163.179 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 241 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 176.125 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 241 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 177.257 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 232 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 179.911 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity3ELS1_3EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 232 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 184.294 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 247 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 167.481 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb0ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 247 registers, used 1 barriers, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 165.034 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E13__nv_bfloat16L11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 240 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 177.079 ms
ptxas info    : Compiling entry function '_Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf' for 'sm_89'
ptxas info    : Function properties for _Z24qk_int_sv_f8_attn_kernelILj128ELj64ELj32ELj64ELj64EL8DataType1EL16QuantGranularity2ELS1_2EfLb0E6__halfL11ComputeUnit1EL8MaskMode1ELb1ELb0ELb0ELb0EEvPaS5_S5_PT9_PfS8_S8_S8_S8_jjjjjjjjjjjjjjjf
    32 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 240 registers, used 1 barriers, 32 bytes cumulative stack size, 488 bytes cmem[0], 8 bytes cmem[2]
ptxas info    : Compile time = 179.773 ms
In file included from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5978,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/common_functions.h:303,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/host_runtime.h:285,
                 from /data/vae-sage2-20261207/tmp/tmpxft_0009e66a_00000000-6_sm89_qk_int8_sv_f8_accum_f32_attn.cudafe1.stub.c:8,
                 from tmpxft_0009e66a_00000000-6_sm89_qk_int8_sv_f8_accum_f32_attn.cudafe1.stub.c:1:
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5990:1: error: declaration of ‘double sinpi(double)’ has a different exception specifier
 5990 | __func__(double sinpi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2556:15: note: from previous declaration ‘double sinpi(double) noexcept’
 2556 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5992:1: error: declaration of ‘double cospi(double)’ has a different exception specifier
 5992 | __func__(double cospi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2601:15: note: from previous declaration ‘double cospi(double) noexcept’
 2601 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6010:1: error: declaration of ‘float sinpif(float)’ has a different exception specifier
 6010 | __func__(float sinpif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2579:14: note: from previous declaration ‘float sinpif(float) noexcept’
 2579 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x) noexcept (true);
      |              ^~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6012:1: error: declaration of ‘float cospif(float)’ has a different exception specifier
 6012 | __func__(float cospif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2623:14: note: from previous declaration ‘float cospif(float) noexcept’
 2623 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x) noexcept (true);
      |              ^~~~~~
ninja: build stopped: subcommand failed.
building 'sageattention._fused' extension
[1/2] c++ -MMD -MF /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/pybind.o.d -pthread -Wno-unused-result -Wsign-compare -Wunreachable-code -DNDEBUG -g -fwrapv -O3 -Wall -O3 -fstack-protector -fstack-clash-protection -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2 -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer -fPIC -fPIC -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/pybind.cpp -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/pybind.o -g -O3 -fopenmp -lgomp -std=c++17 -DENABLE_BF16 -g0 -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_fused
[2/2] /data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/fused.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/fused.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/fused.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_fused
FAILED: /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/fused.o
/data/video-inference-assets/sage2-20261207/cuda-12.8/bin/nvcc --generate-dependencies-with-compile --dependency-output /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/fused.o.d -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include -I/home/shinku/projects/video-inference-course/.course/lib/base/torch/include/torch/csrc/api/include -I/data/video-inference-assets/sage2-20261207/cuda-12.8/include -I/home/shinku/projects/video-inference-course/.venv/include -I/home/shinku/projects/visual-reasoning/.runtime/python/cpython-3.10.22-linux-x86_64-gnu/include/python3.10 -c -c /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/fused.cu -o /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/build/temp.linux-x86_64-cpython-310/sageattention._fused/csrc/fused/fused.o -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options ''"'"'-fPIC'"'"'' -O3 -std=c++17 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ --use_fast_math --threads=8 -Xptxas=-v -diag-suppress=174 -D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_89,code=sm_89 -DTORCH_API_INCLUDE_EXTENSION_H '-DPYBIND11_COMPILER_TYPE="_gcc"' '-DPYBIND11_STDLIB="_libstdcpp"' '-DPYBIND11_BUILD_ABI="_cxxabi1018"' -DTORCH_EXTENSION_NAME=_fused
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/fused.cu:21:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
In file included from /data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/fused.cu:21:
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/../utils.cuh:36:37: warning: backslash-newline at end of file
   36 | #define CHECK_LASTDIM_CONTIGUOUS(x) \
      |
/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/fused.cu(381): warning #549-D: variable "block_sum_val" is used before its value is set
      s_mean_val = block_sum_val / fp8_padded_num_tokens;
                   ^
          detected during instantiation of "void MeanScaleKernel<pad_size,sub_mean,T>(T *, int8_t *, float *, float *, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) [with pad_size=64U, sub_mean=false, T=half]" at line 986

Remark: The warnings can be suppressed with "-diag-suppress <warning-number>"

/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/csrc/fused/fused.cu(381): warning #549-D: variable "block_sum_val" is used before its value is set
      s_mean_val = block_sum_val / fp8_padded_num_tokens;
                   ^
          detected during instantiation of "void MeanScaleKernel<pad_size,sub_mean,T>(T *, int8_t *, float *, float *, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) [with pad_size=64U, sub_mean=false, T=nv_bfloat16]" at line 986

ptxas info    : 11 bytes gmem, 88 bytes cmem[4]
ptxas info    : Compiling entry function '_Z15MeanScaleKernelILj64ELb1E13__nv_bfloat16EvPT1_PaPfS4_fjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15MeanScaleKernelILj64ELb1E13__nv_bfloat16EvPT1_PaPfS4_fjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 39 registers, used 1 barriers, 392 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 27.464 ms
ptxas info    : Compiling entry function '_Z15MeanScaleKernelILj64ELb1E6__halfEvPT1_PaPfS4_fjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15MeanScaleKernelILj64ELb1E6__halfEvPT1_PaPfS4_fjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 39 registers, used 1 barriers, 392 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 21.572 ms
ptxas info    : Compiling entry function '_Z15MeanScaleKernelILj64ELb0E13__nv_bfloat16EvPT1_PaPfS4_fjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15MeanScaleKernelILj64ELb0E13__nv_bfloat16EvPT1_PaPfS4_fjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 1 barriers, 260 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 16.580 ms
ptxas info    : Compiling entry function '_Z15MeanScaleKernelILj64ELb0E6__halfEvPT1_PaPfS4_fjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15MeanScaleKernelILj64ELb0E6__halfEvPT1_PaPfS4_fjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 1 barriers, 260 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 16.480 ms
ptxas info    : Compiling entry function '_Z25TransposePadPermuteKernelILj128ELj64ELb1E13__nv_bfloat16EvPT2_S2_jjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z25TransposePadPermuteKernelILj128ELj64ELb1E13__nv_bfloat16EvPT2_S2_jjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 21 registers, used 1 barriers, 32768 bytes smem, 396 bytes cmem[0]
ptxas info    : Compile time = 2.722 ms
ptxas info    : Compiling entry function '_Z25TransposePadPermuteKernelILj64ELj64ELb1E13__nv_bfloat16EvPT2_S2_jjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z25TransposePadPermuteKernelILj64ELj64ELb1E13__nv_bfloat16EvPT2_S2_jjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 19 registers, used 1 barriers, 16384 bytes smem, 396 bytes cmem[0]
ptxas info    : Compile time = 2.647 ms
ptxas info    : Compiling entry function '_Z25TransposePadPermuteKernelILj128ELj64ELb1E6__halfEvPT2_S2_jjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z25TransposePadPermuteKernelILj128ELj64ELb1E6__halfEvPT2_S2_jjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 21 registers, used 1 barriers, 32768 bytes smem, 396 bytes cmem[0]
ptxas info    : Compile time = 2.651 ms
ptxas info    : Compiling entry function '_Z25TransposePadPermuteKernelILj64ELj64ELb1E6__halfEvPT2_S2_jjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z25TransposePadPermuteKernelILj64ELj64ELb1E6__halfEvPT2_S2_jjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 19 registers, used 1 barriers, 16384 bytes smem, 396 bytes cmem[0]
ptxas info    : Compile time = 2.632 ms
ptxas info    : Compiling entry function '_Z13SubMeanKernelILj128ELj64ELj1E13__nv_bfloat16EvPT2_S2_P6__halfjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z13SubMeanKernelILj128ELj64ELj1E13__nv_bfloat16EvPT2_S2_P6__halfjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 16 registers, used 0 barriers, 412 bytes cmem[0]
ptxas info    : Compile time = 2.667 ms
ptxas info    : Compiling entry function '_Z13SubMeanKernelILj64ELj128ELj1E13__nv_bfloat16EvPT2_S2_P6__halfjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z13SubMeanKernelILj64ELj128ELj1E13__nv_bfloat16EvPT2_S2_P6__halfjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 16 registers, used 0 barriers, 412 bytes cmem[0]
ptxas info    : Compile time = 2.565 ms
ptxas info    : Compiling entry function '_Z13SubMeanKernelILj128ELj64ELj1E6__halfEvPT2_S2_PS0_jjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z13SubMeanKernelILj128ELj64ELj1E6__halfEvPT2_S2_PS0_jjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 18 registers, used 0 barriers, 412 bytes cmem[0]
ptxas info    : Compile time = 2.243 ms
ptxas info    : Compiling entry function '_Z13SubMeanKernelILj64ELj128ELj1E6__halfEvPT2_S2_PS0_jjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z13SubMeanKernelILj64ELj128ELj1E6__halfEvPT2_S2_PS0_jjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 18 registers, used 0 barriers, 412 bytes cmem[0]
ptxas info    : Compile time = 2.248 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj32ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj32ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.540 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj32ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj32ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.480 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj16ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj16ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.539 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj16ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj16ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.480 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj32ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj32ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.575 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj32ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj32ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.459 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj16ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj16ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.632 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj16ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj16ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.591 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 8.279 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.254 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 25 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.241 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb1E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.248 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 8.225 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.299 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.272 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb1E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 6.245 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 33 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 7.366 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.534 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.545 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.997 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj128ELj2ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 33 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 7.560 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj128ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.532 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj64ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.598 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj64ELj1ELb0ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.557 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj128ELj2ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj128ELj2ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 33 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 7.832 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj128ELj1ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj128ELj1ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.668 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj64ELj1ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj64ELj1ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.712 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj64ELj1ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj64ELj1ELb1ELb0E13__nv_bfloat16EvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.719 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj128ELj2ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj128ELj2ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 33 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 7.803 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj128ELj1ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj128ELj1ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.692 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj128ELj64ELj1ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj128ELj64ELj1ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 27 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.737 ms
ptxas info    : Compiling entry function '_Z15QuantInt8KernelILj64ELj64ELj1ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj' for 'sm_89'
ptxas info    : Function properties for _Z15QuantInt8KernelILj64ELj64ELj1ELb1ELb0E6__halfEvPT4_S2_PaPffjjjjjjjjjjj
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 26 registers, used 1 barriers, 132 bytes smem, 432 bytes cmem[0]
ptxas info    : Compile time = 5.611 ms
In file included from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5978,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/common_functions.h:303,
                 from /data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/host_runtime.h:285,
                 from /data/vae-sage2-20261207/tmp/tmpxft_0009e7da_00000000-6_fused.cudafe1.stub.c:8,
                 from tmpxft_0009e7da_00000000-6_fused.cudafe1.stub.c:1:
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5990:1: error: declaration of ‘double sinpi(double)’ has a different exception specifier
 5990 | __func__(double sinpi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2556:15: note: from previous declaration ‘double sinpi(double) noexcept’
 2556 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:5992:1: error: declaration of ‘double cospi(double)’ has a different exception specifier
 5992 | __func__(double cospi(double a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2601:15: note: from previous declaration ‘double cospi(double) noexcept’
 2601 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x) noexcept (true);
      |               ^~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6010:1: error: declaration of ‘float sinpif(float)’ has a different exception specifier
 6010 | __func__(float sinpif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2579:14: note: from previous declaration ‘float sinpif(float) noexcept’
 2579 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x) noexcept (true);
      |              ^~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:6012:1: error: declaration of ‘float cospif(float)’ has a different exception specifier
 6012 | __func__(float cospif(float a));
      | ^~~~~~~~
/data/video-inference-assets/sage2-20261207/cuda-12.8/include/crt/math_functions.h:2623:14: note: from previous declaration ‘float cospif(float) noexcept’
 2623 | extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x) noexcept (true);
      |              ^~~~~~
ninja: build stopped: subcommand failed.
Traceback (most recent call last):
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/utils/cpp_extension.py", line 2595, in _run_ninja_build
    subprocess.run(
  File "/home/shinku/projects/video-inference-course/.course/runtime/python/lib/python3.10/subprocess.py", line 526, in run
    raise CalledProcessError(retcode, process.args,
subprocess.CalledProcessError: Command '['ninja', '-v', '-j', '3']' returned non-zero exit status 1.

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/setup.py", line 264, in <module>
    setup(
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/__init__.py", line 117, in setup
    return distutils.core.setup(**attrs)  # type: ignore[return-value]
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/core.py", line 168, in setup
    return run_commands(dist)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/core.py", line 184, in run_commands
    dist.run_commands()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/dist.py", line 1028, in run_commands
    self.run_command(cmd)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/dist.py", line 1106, in run_command
    super().run_command(command)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/dist.py", line 1047, in run_command
    cmd_obj.run()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/command/build_ext.py", line 108, in run
    _build_ext.run(self)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/command/build_ext.py", line 382, in run
    self.build_extensions()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/utils/cpp_extension.py", line 1072, in build_extensions
    build_ext.build_extensions(self)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/command/build_ext.py", line 496, in build_extensions
    self._build_extensions_parallel()
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/command/build_ext.py", line 519, in _build_extensions_parallel
    fut.result()
  File "/home/shinku/projects/video-inference-course/.course/runtime/python/lib/python3.10/concurrent/futures/_base.py", line 458, in result
    return self.__get_result()
  File "/home/shinku/projects/video-inference-course/.course/runtime/python/lib/python3.10/concurrent/futures/_base.py", line 403, in __get_result
    raise self._exception
  File "/home/shinku/projects/video-inference-course/.course/runtime/python/lib/python3.10/concurrent/futures/thread.py", line 58, in run
    result = self.fn(*self.args, **self.kwargs)
  File "/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/setup.py", line 259, in build_extension
    objects = super().build_extension(ext)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/command/build_ext.py", line 273, in build_extension
    _build_ext.build_extension(self, ext)
  File "/home/shinku/projects/video-inference-course/.course/lib/base/setuptools/_distutils/command/build_ext.py", line 585, in build_extension
    objects = self.compiler.compile(
  File "/data/video-inference-assets/sage2-20261207/SageAttention-2.2.0/setup.py", line 250, in compile_new
    return compile_orig(*args, **{
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/utils/cpp_extension.py", line 856, in unix_wrap_ninja_compile
    _write_ninja_file_and_compile_objects(
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/utils/cpp_extension.py", line 2227, in _write_ninja_file_and_compile_objects
    _run_ninja_build(
  File "/home/shinku/projects/video-inference-course/.course/lib/base/torch/utils/cpp_extension.py", line 2612, in _run_ninja_build
    raise RuntimeError(message) from e
RuntimeError: Error compiling objects for extension

~~~
