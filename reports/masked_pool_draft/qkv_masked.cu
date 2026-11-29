// Only persistent KV stores are gated; Q/gate arithmetic is unchanged.
// Additive grid.y batch lift; see lift_sources.py for provenance.
// Derived from out_exact<8,24,4> and prepare_exact<32>, unchanged per-output arithmetic.
// Q uses sixteen serial FMA chains; KV and gates retain their different native trees.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cassert>

#ifdef NDEBUG
#error "Position assertions must remain enabled"
#endif

using BF = __nv_bfloat16;

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    unsigned shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared), "l"(src) : "memory");
}

__global__ void masked_qkv_fused(const BF* x, const BF* wq, const BF* wk, const BF* wv,
                          const BF* wg, const BF* bg, const float* cosine, const float* sine,
                          const int32_t* lengths, BF* full_k, BF* full_v,
                          BF* raw_key, BF* rotated_q, BF* gates, const int32_t* active, int64_t capacity) {
    const int batch = blockIdx.y;
    x += batch * 768; lengths += batch;
    full_k += batch * capacity * 48; full_v += batch * capacity * 48;
    raw_key += batch * 32 * 48; rotated_q += batch * 768; gates += batch * 48;
    constexpr int PREFETCH = 32;
    // Uniform per-CTA rejection precedes every global write, including gates.
    // Widen before subtracting so INT_MIN lengths cannot overflow.
    const int64_t position = static_cast<int64_t>(lengths[0]) - 1;
    if (position < 0 || position >= capacity) {
        assert(false && "v2 prepare position outside cache capacity");
        return;
    }
    cosine += position * 48;
    sine += position * 48;
    __shared__ __align__(16) BF sx[768];
    __shared__ __align__(16) BF sw[16][784];
    __shared__ __align__(16) BF sg[768];
    __shared__ BF rounded[16];
    if (blockIdx.x < 48) {
        // Each CTA computes eight matching lower/upper RoPE rows. The native
        // Q GEMV chain is independent for each half; no cross-CTA dependency.
        const int head = blockIdx.x / 3;
        const int tile = (blockIdx.x % 3) * 8;
        const int thread = threadIdx.x;
        const int lane16 = thread % 16;
        const int local_row = thread / 16;
        for (int i = thread; i < 96; i += 128)
            copy16(sx + i * 8, x + i * 8);
        for (int i = thread; i < 16 * 96; i += 128) {
            const int local = i / 96;
            const int row = head * 48 + tile + local % 8 + (local / 8) * 24;
            copy16(sw[local] + (i % 96) * 8, wq + row * 768 + (i % 96) * 8);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        float acc0 = 0.f, acc1 = 0.f;
        #pragma unroll 1
        for (int offset = 0; offset < 48; offset += 24) {
            float xv[24], w0[24], w1[24];
            #pragma unroll
            for (int i = 0; i < 24; ++i) {
                const int col = (offset + i) * 16 + lane16;
                xv[i] = __bfloat162float(sx[col]);
                w0[i] = __bfloat162float(sw[local_row][col]);
                w1[i] = __bfloat162float(sw[local_row + 8][col]);
            }
            #pragma unroll
            for (int i = 0; i < 24; ++i) {
                acc0 = __fmaf_rn(w0[i], xv[i], acc0);
                acc1 = __fmaf_rn(w1[i], xv[i], acc1);
            }
        }
        #pragma unroll
        for (int delta = 8; delta; delta >>= 1) {
            acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffff, acc0, delta, 16));
            acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffff, acc1, delta, 16));
        }
        if (lane16 == 0) {
            asm volatile("fma.rn.f32 %0, %1, 0f3f800000, 0f00000000;" : "=f"(acc0) : "f"(acc0));
            asm volatile("fma.rn.f32 %0, %1, 0f3f800000, 0f00000000;" : "=f"(acc1) : "f"(acc1));
            const float q0 = __bfloat162float(__float2bfloat16_rn(acc0));
            const float q1 = __bfloat162float(__float2bfloat16_rn(acc1));
            const int dim0 = tile + local_row, dim1 = dim0 + 24;
            const float pair0 = __fmul_rn(q1, -1.f), pair1 = __fmul_rn(q0, 1.f);
            rotated_q[head * 48 + dim0] = __float2bfloat16_rn(__fadd_rn(
                __fmul_rn(q0, cosine[dim0]), __fmul_rn(pair0, sine[dim0])));
            rotated_q[head * 48 + dim1] = __float2bfloat16_rn(__fadd_rn(
                __fmul_rn(q1, cosine[dim1]), __fmul_rn(pair1, sine[dim1])));
        }
        return;
    }
    const int pid = blockIdx.x - 48;
    const bool key = pid < 24;
    const int dim0 = key ? pid : (pid - 24) * 2;
    const int dim1 = key ? pid + 24 : dim0 + 1;
    const BF* weight = key ? wk : wv;
    for (int i = threadIdx.x; i < 384; i += blockDim.x) {
        const int vector = i % 96;
        const int group = i / 96;
        BF* dst = group == 0 ? sx : group == 1 ? sw[0] : group == 2 ? sw[1] : sg;
        const BF* src = group == 0 ? x : group == 1 ? weight + dim0 * 768 :
                        group == 2 ? weight + dim1 * 768 : wg + pid * 768;
        copy16(dst + vector * 8, src + vector * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (warp == 0) {
        float acc = 0.0f;
        if (lane < 2) {
            for (int offset = 0; offset < 384; offset += PREFETCH) {
                float xv[PREFETCH], wv[PREFETCH];
                #pragma unroll
                for (int j = 0; j < PREFETCH; ++j) {
                    const int local = offset + j;
                    const int col = (local / 64) * 128 + lane * 64 + local % 64;
                    xv[j] = __bfloat162float(sx[col]);
                    wv[j] = __bfloat162float(sg[col]);
                }
                #pragma unroll
                for (int j = 0; j < PREFETCH; ++j) acc = __fmaf_rn(wv[j], xv[j], acc);
            }
        }
        float other = __shfl_xor_sync(0xffffffff, acc, 1);
        if (lane == 0) {
            float value = __fmaf_rn(__fadd_rn(acc, other), 1.0f, 0.0f);
            value = __bfloat162float(__float2bfloat16_rn(__fadd_rn(value, __bfloat162float(bg[pid]))));
            float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-value)));
            gates[pid] = __float2bfloat16_rn(sigmoid);
        }
    } else if (warp < 3) {
        const int row = warp - 1;
        float part[8];
        #pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            float product[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = chunk * 128 + lane + j * 32;
                product[j] = col < 768 ? __fmaf_rn(__bfloat162float(sw[row][col]), __bfloat162float(sx[col]), 0.0f) : 0.0f;
            }
            float value = __fadd_rn(__fadd_rn(product[0], product[2]), __fadd_rn(product[1], product[3]));
            #pragma unroll
            for (int delta = 16; delta; delta /= 2)
                value = __fadd_rn(value, __shfl_xor_sync(0xffffffff, value, delta));
            part[chunk] = value;
        }
        if (lane == 0) {
            const float s0 = __fadd_rn(part[0], part[4]);
            const float s1 = __fadd_rn(part[1], part[5]);
            const float s2 = __fadd_rn(part[2], part[6]);
            const float s3 = __fadd_rn(part[3], part[7]);
            const float value = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
            rounded[row] = __float2bfloat16_rn(__fmaf_rn(value, 1.0f, 0.0f));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && active[batch] != 0) {
        const int64_t offset = position * 48;
        if (key) {
            const int64_t raw_offset = (position % 32) * 48;
            raw_key[raw_offset + dim0] = rounded[0];
            raw_key[raw_offset + dim1] = rounded[1];
            const float k0 = __bfloat162float(rounded[0]), k1 = __bfloat162float(rounded[1]);
            const float neg = __uint_as_float(__float_as_uint(k1) ^ 0x80000000u);
            full_k[offset + dim0] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(k0, cosine[dim0]), __fmul_rn(neg, sine[dim0])));
            full_k[offset + dim1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(k1, cosine[dim1]), __fmul_rn(k0, sine[dim1])));
        } else {
            full_v[offset + dim0] = rounded[0];
            full_v[offset + dim1] = rounded[1];
        }
    }
}

extern "C" int masked_qkv_launch(const BF* x, const BF* wq, const BF* wk, const BF* wv,
                           const BF* wg, const BF* bg, const float* cosine, const float* sine,
                           const int32_t* lengths, BF* full_k, BF* full_v, BF* raw_key,
                           BF* rotated_q, BF* gates, const int32_t* active, int64_t capacity, int batch, cudaStream_t stream) {
    if (capacity != 16384) return static_cast<int>(cudaErrorInvalidValue);
    masked_qkv_fused<<<dim3(96,batch),128,0,stream>>>(x,wq,wk,wv,wg,bg,cosine,sine,lengths,
                                full_k,full_v,raw_key,rotated_q,gates,active,capacity);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int masked_qkv_abi_version() { return 1; }
extern "C" const char* masked_qkv_error_string(int code) { return cudaGetErrorString(static_cast<cudaError_t>(code)); }
