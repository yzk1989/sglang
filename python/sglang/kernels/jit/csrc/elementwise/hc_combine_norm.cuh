#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {
struct HcCombineNormParams {
  const void* block_output;
  const void* residual;
  const void* normed_residual;
  const void* inject_weight;
  void* output;
  const void* norm_weight;
  void* norm_output;
  float eps;
};
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(256) void hc_combine_norm_kernel(const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kNumThreads = 256;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;            // 1280 for 4x2560
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kNumThreads;  // 5 for 4x2560
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;      // 320 for 2560
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;

  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  const uint32_t m = blockIdx.x;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto w_ptr = static_cast<const Float*>(params.inject_weight);
  const auto out_ptr = pointer::offset<Float>(params.output, static_cast<int64_t>(m) * kRowSize);

  PDLWaitPrimary<kUsePDL>();

  // Phase 1: gate values a_c, accumulated in fp32 and reduced across the CTA.
  Storage n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j] = gmem.load(n_ptr, j);
  }

  float acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const auto wc_ptr = w_ptr + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const Storage w_vec = gmem.load(wc_ptr, j);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    acc[c] = warp::reduce_sum(sum);
  }

  __shared__ float smem[kHcCount][kNumWarps];
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
      smem[c][warp_id] = acc[c];
    }
  }
  __syncthreads();
  __shared__ float a_shared[kHcCount];
  if (threadIdx.x < kHcCount) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total += smem[threadIdx.x][w];
    }
    a_shared[threadIdx.x] = 2.0f / (1.0f + math::exp(-total / kHcCount));
  }
  __syncthreads();

  // The shared tile decouples the gate and normalization thread layouts,
  // keeping the entire rounded output out of the register live set.
  __shared__ Float rounded[kRowSize];
#pragma unroll
  for (uint32_t j=0;j<kVecsPerThread;++j) {
    const uint32_t vi=threadIdx.x+j*kNumThreads;
    const uint32_t c=vi/kVecsPerBranch;
    const Storage rv=gmem.load(r_ptr,j);
    Storage yv,result; yv.load(y_ptr,vi%kVecsPerBranch);
#pragma unroll
    for (uint32_t i=0;i<4;++i) {
      const auto [rx,ry]=cast<fp32x2_t>(rv[i]);
      const auto [yx,yy]=cast<fp32x2_t>(yv[i]);
      result[i]=cast<Float2>(fp32x2_t{rx+a_shared[c]*yx,ry+a_shared[c]*yy});
    }
    gmem.store(out_ptr,result,j);
    result.store(rounded,vi);
  }
  __syncthreads();
  // Two warps own each normalization group. Stream the shared tile twice
  // rather than holding 40 values per thread across the reduction.
  constexpr uint32_t kNormThreads=64;
  constexpr uint32_t kNormLoads=kVecsPerBranch/kNormThreads;
  static_assert(kHcCount*kNormThreads==kNumThreads);
  const uint32_t c=threadIdx.x/kNormThreads;
  const uint32_t t=threadIdx.x%kNormThreads;
  float sum=0.0f;
#pragma unroll
  for (uint32_t j=0;j<kNormLoads;++j) {
    Storage v;v.load(rounded,c*kVecsPerBranch+t+j*kNormThreads);
#pragma unroll
    for (uint32_t i=0;i<4;++i) {
      const auto [x,y]=cast<fp32x2_t>(v[i]);sum+=x*x+y*y;
    }
  }
  sum=warp::reduce_sum(sum);
  __shared__ float totals[kHcCount][2];
  if (lane==0) totals[c][t/32]=sum;
  __syncthreads();
  const float inv=math::rsqrt((totals[c][0]+totals[c][1])/kHiddenSize+params.eps);
  const auto nw=static_cast<const Float*>(params.norm_weight);
  const auto no=pointer::offset<Float>(params.norm_output,static_cast<int64_t>(m)*kRowSize);
#pragma unroll
  for (uint32_t j=0;j<kNormLoads;++j) {
    const uint32_t vi=c*kVecsPerBranch+t+j*kNormThreads;
    Storage v,wv,result;v.load(rounded,vi);wv.load(nw,vi);
#pragma unroll
    for (uint32_t i=0;i<4;++i) {
      const auto [x,y]=cast<fp32x2_t>(v[i]);
      const auto [wx,wy]=cast<fp32x2_t>(wv[i]);
      result[i]=cast<Float2>(fp32x2_t{x*inv*(1.0f+wx),y*inv*(1.0f+wy)});
    }
    result.store(no,vi);
  }
  PDLTriggerSecondary<kUsePDL>();
}
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineNormKernel {
  static_assert(sizeof(DType) == 2, "HcCombine only supports 2-byte dtypes");
  static_assert(kHcCount > 0, "kHcCount must be positive");
  static_assert(kHiddenSize > 0 && kHiddenSize % 8 == 0, "kHiddenSize must be a multiple of 8");
  static_assert((kHcCount * kHiddenSize) % (256 * 8) == 0, "kHcCount * kHiddenSize must be a multiple of 2048");
  static constexpr auto kernel = hc_combine_norm_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;
  static constexpr uint32_t kBlockSize = 256;

  /**
   * \brief Validate tensors and launch one CTA per token row.
   * \param block_output    [M, H] contiguous
   * \param residual        [M, HC * H] contiguous
   * \param normed_residual [M, HC * H] contiguous, same dtype/device as residual
   * \param inject_weight   [HC, HC * H] contiguous, same dtype/device as residual
   * \param output          [M, HC * H] contiguous, same shape/dtype/device as residual
   */
  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView norm_output, float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, kHiddenSize})  // block_output
        .with_dtype<DType>()
        .with_device(device)
        .verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})  // residual, normed_residual, output
        .with_dtype<DType>()
        .with_device(device)
        .verify(residual)
        .verify(normed_residual)
        .verify(output);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize})  // inject_weight
        .with_dtype<DType>()
        .with_device(device)
        .verify(inject_weight);

    TensorMatcher({M, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(norm_output);
    TensorMatcher({kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(norm_weight);
    const auto params = HcCombineNormParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .output = output.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .norm_output = norm_output.data_ptr(),
        .eps = eps,
    };

    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    LaunchKernel(num_tokens, kBlockSize, device.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

} // namespace sglang
