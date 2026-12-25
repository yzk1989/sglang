/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// JIT dispatch entry for the SM90 Q8KV8 sparse MLA prefill kernel.
#pragma once
#include <tvm/ffi/container/tensor.h>

#include "kernel.cuh"
namespace sglang {
void sparse_qsa_q8kv8_dispatch(tvm::ffi::TensorView q, tvm::ffi::TensorView kv, tvm::ffi::TensorView indices,
                               tvm::ffi::TensorView scale, tvm::ffi::TensorView out, tvm::ffi::TensorView max_logits,
                               tvm::ffi::TensorView lse, double sm_scale, int64_t cuda_stream) {
  SparseQsaQ8Kv8PrefillParams p{};
  p.s_q = q.size(0);
  p.s_kv = kv.size(0);
  p.h_q = q.size(1);
  p.h_kv = 1;
  p.d_qk = 256;
  p.d_v = 256;
  p.topk = indices.size(2);
  p.sm_scale_div_log2 = static_cast<float>(sm_scale) * CUDART_L2E_F;
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.kv = reinterpret_cast<const uint8_t*>(kv.data_ptr());
  p.indices = static_cast<int*>(indices.data_ptr());
  p.q_scale_ptr = static_cast<const float*>(scale.data_ptr());
  p.kv_scale_ptr = static_cast<const float*>(scale.data_ptr());
  p.stride_q_s_q = p.h_q * 256;
  p.stride_q_h_q = 256;
  p.stride_kv_s_kv = 512;
  p.stride_kv_h_kv = 512;
  p.stride_indices_s_q = p.topk;
  p.stride_indices_h_kv = p.topk;
  p.out = reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr());
  p.max_logits = static_cast<float*>(max_logits.data_ptr());
  p.lse = static_cast<float*>(lse.data_ptr());
  KU_CUDA_CHECK(cudaSetDevice(q.device().device_id));
  p.stream = reinterpret_cast<cudaStream_t>(cuda_stream);
  sm90::qsa_fwd::run_sparse_qsa_q8kv8_prefill_kernel<256, false, false>(p);
}
// Direct pool variant: indices address flattened [slot, KV head] rows.
void sparse_qsa_q8kv8_direct_dispatch(tvm::ffi::TensorView q, tvm::ffi::TensorView k,
    tvm::ffi::TensorView v, tvm::ffi::TensorView indices, tvm::ffi::TensorView q_scale,
    tvm::ffi::TensorView identity, tvm::ffi::TensorView out,
    tvm::ffi::TensorView max_logits, tvm::ffi::TensorView lse,
    double sm_scale, int64_t cuda_stream) {
  SparseQsaQ8Kv8PrefillParams p{};
  p.s_q=q.size(0); p.s_kv=k.size(0)*k.size(1); p.h_q=64; p.h_kv=1;
  p.d_qk=256; p.d_v=256; p.topk=indices.size(2);
  p.sm_scale_div_log2=static_cast<float>(sm_scale)*CUDART_L2E_F;
  p.q=reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.kv=reinterpret_cast<const uint8_t*>(k.data_ptr());
  p.v=reinterpret_cast<const uint8_t*>(v.data_ptr());
  p.indices=static_cast<int*>(indices.data_ptr());
  p.q_scale_ptr=static_cast<const float*>(q_scale.data_ptr());
  p.q_scale_per_row=true;
  p.kv_scale_ptr=static_cast<const float*>(identity.data_ptr());
  p.stride_q_s_q=64*256; p.stride_q_h_q=256;
  p.stride_kv_s_kv=256; p.stride_kv_h_kv=256;
  p.stride_indices_s_q=p.topk; p.stride_indices_h_kv=p.topk;
  p.out=reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr());
  p.max_logits=static_cast<float*>(max_logits.data_ptr());
  p.lse=static_cast<float*>(lse.data_ptr());
  KU_CUDA_CHECK(cudaSetDevice(q.device().device_id));
  p.stream=reinterpret_cast<cudaStream_t>(cuda_stream);
  sm90::qsa_fwd::run_sparse_qsa_q8kv8_prefill_kernel<256,false,false>(p);
}
}  // namespace sglang
