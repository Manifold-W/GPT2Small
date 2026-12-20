// gfx906 only. Each query tile sees all keys up to the tile's right edge.
// Build with hipcc -O3 --offload-arch=gfx906 -fPIC -shared -x hip causal_softmax.hip -o causal_softmax.so
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

template<bool backward, int cols>
__global__ void causal_tile(const half *input, const half *grad, half *output, int height) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    int lane = threadIdx.x % 64;
    int base = row * cols + lane;
    int last = (row & (height - 1)) + cols - height;
    constexpr int width = cols / 64;
    float x[width], g[width];
    float maxval = -INFINITY;
    #pragma unroll
    for (int i = 0; i < width; ++i) {
        bool valid = lane + 64*i <= last;
        x[i] = valid ? __half2float(input[base + 64*i]) : (backward ? 0.f : -INFINITY);
        if (backward)
            g[i] = valid ? __half2float(grad[base + 64*i]) : 0.f;
        else
            maxval = fmaxf(maxval, x[i]);
    }
    if (!backward) {
        #pragma unroll
        for (int d = 32; d; d /= 2)
            maxval = fmaxf(maxval, __shfl_xor(maxval, d, 64));
    }
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < width; ++i) {
        if (!backward) x[i] = expf(x[i] - maxval);
        sum += backward ? x[i] * g[i] : x[i];
    }
    #pragma unroll
    for (int d = 32; d; d /= 2) sum += __shfl_xor(sum, d, 64);
    #pragma unroll
    for (int i = 0; i < width; ++i)
        output[base + 64*i] = __float2half(backward ? x[i] * (g[i] - sum) : x[i] / sum);
    return;
}

template<int cols>
int launch(const half *input, const half *grad, half *out, int rows, int height, hipStream_t stream) {
    if (grad)
        causal_tile<true,cols><<<rows/4,256,0,stream>>>(input, grad, out, height);
    else
        causal_tile<false,cols><<<rows/4,256,0,stream>>>(input, nullptr, out, height);
    return hipGetLastError();
}

extern "C" int causal_rect(const half *input, const half *grad, half *out,
                           int rows, int height, int cols, hipStream_t stream) {
    switch (cols) {
        case 256: return launch<256>(input, grad, out, rows, height, stream);
        case 512: return launch<512>(input, grad, out, rows, height, stream);
        case 768: return launch<768>(input, grad, out, rows, height, stream);
        case 1024: return launch<1024>(input, grad, out, rows, height, stream);
        default: return -1;
    }
}
