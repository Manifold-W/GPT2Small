// GPT-2, gfx906. Each 1024-thread block reduces one padded vocabulary row.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

constexpr int V = 50304;
template<bool Max>
__device__ inline float wave(float x) {
    #pragma unroll
    for (int d = 32; d; d /= 2) {
        float y = __shfl_xor(x, d, 64);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Max>
__device__ inline float reduce(float x, float* scratch) {
    int tid = threadIdx.x;
    x = wave<Max>(x);
    if ((tid & 63) == 0) scratch[tid / 64] = x;
    __syncthreads();
    int lane = tid & 63;
    x = lane < 16 ? scratch[lane] : (Max ? -INFINITY : 0.f);
    __syncthreads();
    return wave<Max>(x);
}

__global__ void __launch_bounds__(1024) row_loss(const half* logits, const long long* target,
                         float* losses, float* normalizer) {
    __shared__ float scratch[16];
    int row = blockIdx.x;
    const half* x = logits + row * V;
    float values[50], mx = -INFINITY, sum = 0;
    #pragma unroll
    for (int i=0; i<50; ++i) {
        int col = threadIdx.x + i * 1024;
        values[i] = col < V ? __half2float(x[col]) : -INFINITY;
        mx = fmaxf(mx, values[i]);
    }
    mx = reduce<true>(mx, scratch);
    #pragma unroll
    for (int i=0; i<50; ++i) sum += expf(values[i] - mx);
    float logsum = logf(reduce<false>(sum, scratch));
    if (threadIdx.x == 0) {
        long long t = target[row];
        normalizer[2*row] = mx;
        normalizer[2*row+1] = logsum;
        losses[row] = (t == -1) ? 0.f :
            ((t >= 0 && t < V) ? (mx - __half2float(x[t])) + logsum : NAN);
    }
    return;
}

__global__ void row_grad(const half* x, const long long* target, const float* normalizer,
                         const float* scale, half* out) {
    int row = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (col >= V) return;
    int index = row * V + col;
    float p = expf((__half2float(x[index]) - normalizer[2*row]) - normalizer[2*row+1]);
    long long t = target[row];
    out[index] = __float2half(t == -1 ? 0.f : (p - float(col == t)) * scale[0]);
    return;
}

extern "C" int cross_entropy(const half* x, const long long* target, float* norm,
                             float* losses, const float* scale, half* out,
                             int rows, hipStream_t stream) {
    if (!out)
        row_loss<<<rows,1024,0,stream>>>(x, target, losses, norm);
    else
        row_grad<<<dim3((V+255)/256,rows),256,0,stream>>>(x,target,norm,scale,out);
    return hipGetLastError();
}
