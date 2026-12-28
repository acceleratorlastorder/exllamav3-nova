#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

class Graph;

// One sequence, five rows, NemoChonk GDP. The caller validates the slice tables.
bool nova_gdn5_launch(
    const half* x, void* state, const int* slots,
    const uintptr_t* trellis, const uintptr_t* suh, const uintptr_t* svh,
    half* xh, const uintptr_t* output, const int* strides, const int* sources, const int* offsets,
    const void* weight, const void* bias, void* expanded, int state_size, bool history,
    int device, cudaStream_t stream, Graph* graph);

// One sequence, two to four rows. Return false if the native K split differs.
bool nova_qkvz_launch(
    const half* x, void* state, const int* slots,
    const uintptr_t* trellis, const uintptr_t* suh, const uintptr_t* svh,
    const uintptr_t* output, const int* strides, const int* sources, const int* offsets,
    const void* weight, const void* bias, void* expanded, int state_size, bool history,
    int rows, int device, cudaStream_t stream, Graph* graph);
