#pragma once

#include <ATen/core/Tensor.h>

class Graph;

// GDP, one sequence, three Householder steps per token. Return false to
// use the native scan and extraction for unsupported shapes and devices.
bool nova_gdp_scan(
    const at::Tensor& qkv, const at::Tensor& g, const at::Tensor& beta,
    at::Tensor& state, at::Tensor& out, const at::Tensor& slots,
    bool history, const c10::optional<at::Tensor>& slots_in, int rows, Graph* graph);
