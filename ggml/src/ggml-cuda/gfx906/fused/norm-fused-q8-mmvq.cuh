#pragma once

// Fused RMS_NORM + MUL → Q8_1 (MMVQ format) for GFX906
// Outputs block_q8_1 compatible with MMVQ kernels (not MMQ format)
// This allows fusion to work during token generation (batch=1)

#include "../../common.cuh"

#if defined(GGML_USE_HIP) && GFX906_GRAPH_FUSION_ENABLED

template <int block_size, bool do_multiply>
__launch_bounds__(256, 8)
static __global__ void rms_norm_f32_to_q8_1_mmvq(
    const float * __restrict__ x,
    block_q8_1 * __restrict__ y,
    const int ncols,
    const int64_t stride_row,
    const int64_t stride_channel,
    const int64_t stride_sample,
    const int64_t ne0_padded,     // output padded column count
    const int64_t ne1,            // number of rows per channel
    const float eps,
    const float * __restrict__ mul = nullptr,
    const int64_t mul_stride_row = 0,
    const int64_t mul_stride_channel = 0,
    const int64_t mul_stride_sample = 0
) {
    const int row = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample = blockIdx.z;
    const int tid = threadIdx.x;

    const float * __restrict__ x_row = x + sample * stride_sample + channel * stride_channel + row * stride_row;
    const float * __restrict__ mul_row = do_multiply ? (mul + sample * mul_stride_sample + channel * mul_stride_channel) : nullptr;

    // Output: contiguous block_q8_1 array
    // Layout: y[sample][channel][row][block] where block iterates over ne0_padded/QK8_1
    const int64_t blocks_per_row = ne0_padded / QK8_1;
    const int64_t row_offset = ((int64_t)sample * gridDim.y + channel) * ne1 + row;
    block_q8_1 * __restrict__ y_row = y + row_offset * blocks_per_row;

    // Shared memory for RMS norm computation
    extern __shared__ float s_buf[];

    // Step 1: Load input and compute sum of squares
    const float4 * __restrict__ x4 = (const float4 *)x_row;
    float4 * s_buf4 = (float4 *)s_buf;
    const int n_float4 = ncols / 4;

    float sum_sq = 0.0f;
    for (int idx = tid; idx < n_float4; idx += block_size) {
        const float4 v = x4[idx];
        s_buf4[idx] = v;
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    // Handle remainder
    const int rem = ncols % 4;
    if (tid < rem) {
        const float v = x_row[n_float4 * 4 + tid];
        s_buf[n_float4 * 4 + tid] = v;
        sum_sq += v * v;
    }
    __syncthreads();

    // Step 2: Reduce sum_sq across block
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float s_reduce[32];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) s_reduce[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        sum_sq = (lane_id < block_size / WARP_SIZE) ? s_reduce[lane_id] : 0.0f;
        sum_sq = warp_reduce_sum(sum_sq);
    }

    // Step 3: Compute RMS scale
    float rms_scale;
    if (tid == 0) {
        rms_scale = rsqrtf(sum_sq / ncols + eps);
        s_reduce[0] = rms_scale;
    }
    __syncthreads();
    rms_scale = s_reduce[0];

    // Step 4: Apply RMS norm + optional MUL, then quantize to Q8_1
    // Each Q8_1 block covers QK8_1=32 elements
    // Process QK8_1 elements per thread group (1 block_q8_1 output per group)
    // With block_size=256 threads, we process 256/QK8_1 = 8 blocks per iteration

    for (int ib = tid / QK8_1; ib < blocks_per_row; ib += block_size / QK8_1) {
        const int iqs = tid % QK8_1;
        const int col = ib * QK8_1 + iqs;

        // Get normalized (and optionally multiplied) value
        float val;
        if (col < ncols) {
            val = s_buf[col] * rms_scale;
            if (do_multiply) {
                val *= mul_row[col % ncols]; // broadcast mul if needed
            }
        } else {
            val = 0.0f;
        }

        // Q8_1 quantization: need max and sum within block (QK8_1=32 values)
        float amax = fabsf(val);
        float sum = val;

        // Reduce within the 32-thread group for this block
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);

        const float d = amax / 127.0f;
        const int8_t q = (amax == 0.0f) ? 0 : (int8_t)__float2int_rn(val / d);

        y_row[ib].qs[iqs] = q;

        if (iqs == 0) {
            y_row[ib].ds = make_half2(__float2half(d), __float2half(sum));
        }
    }
}

// Launch the fused kernel for MMVQ format output
static void ggml_cuda_op_rms_norm_fused_q8_1_mmvq(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * rms_norm_node,
    void * q8_output,
    const float * mul_weights,
    const ggml_tensor * mul_src,
    int64_t ne0_padded,
    int64_t ne1
) {
    const ggml_tensor * src = rms_norm_node->src[0];
    const float * src_d = (const float *)src->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src->type == GGML_TYPE_F32);

    const int64_t ne00 = src->ne[0];
    const int64_t ne01 = src->ne[1];
    const int64_t ne02 = src->ne[2];
    const int64_t ne03 = src->ne[3];

    float eps = 0.0f;
    memcpy(&eps, rms_norm_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src->type);
    GGML_ASSERT(src->nb[0] == ts0);
    const int64_t s01 = src->nb[1] / ts0;
    const int64_t s02 = src->nb[2] / ts0;
    const int64_t s03 = src->nb[3] / ts0;

    const dim3 grid(ne01, ne02, ne03);
    const dim3 block(256);
    const size_t smem = ne00 * sizeof(float);

    if (mul_weights && mul_src) {
        const size_t ts_mul = ggml_type_size(mul_src->type);
        const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
        const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
        const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

        rms_norm_f32_to_q8_1_mmvq<256, true><<<grid, block, smem, stream>>>(
            src_d, (block_q8_1 *)q8_output, ne00, s01, s02, s03,
            ne0_padded, ne1, eps, mul_weights, mul_s01, mul_s02, mul_s03);
    } else {
        rms_norm_f32_to_q8_1_mmvq<256, false><<<grid, block, smem, stream>>>(
            src_d, (block_q8_1 *)q8_output, ne00, s01, s02, s03,
            ne0_padded, ne1, eps);
    }
}

#endif // GGML_USE_HIP && GFX906_GRAPH_FUSION_ENABLED
