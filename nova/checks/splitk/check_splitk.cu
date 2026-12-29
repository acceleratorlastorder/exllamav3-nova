// Compare both split-K implementations at the same partition, including
// all possible last-block choices in the FP32 reduction.
#include <cuda_fp16.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#include "util.h"
#include "util.cuh"
#include "quant/nova_splitk.cuh"

static void check(cudaError_t result)
{
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(result));
    std::exit(1);
}

template<typename T>
struct Buffer
{
    T* ptr = nullptr;
    explicit Buffer(size_t n) { if (n) check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { if (ptr) check(cudaFree(ptr)); }
};

__global__ void fill(half* a, int count, int seed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        unsigned v = (i + 271u * seed) * 2654435761u;
        a[i] = __float2half_rn((int(v >> 22) - 512) / 2048.0f);
    }
}

// The last CTA starts with its own slice, then adds all others in index
// order. A valid tile has one last slice matching every row and column.
template<typename T>
__global__ void allowed(const float* slots, int m, int n, int tile, const half* scales,
                        const T* actual, int* valid)
{
    __shared__ float input[128];
    __shared__ T output[128];
    int x = blockIdx.x * tile;
    int last = blockIdx.z;
    int slices = gridDim.z;
    const float* base = slots + blockIdx.x * slices * m * tile;
    for (int r = 0; r < m; ++r)
    {
        for (int offset = 0; offset < tile; offset += 128)
        {
            for (int j = threadIdx.x; j < 128; j += 32)
            {
                int i = r * tile + offset + j;
                float v = base[last * m * tile + i];
                for (int s = 0; s < slices; ++s)
                    if (s != last) v += base[s * m * tile + i];
                input[j] = v;
            }
            __syncwarp();
            int col = x + offset;
            if constexpr (sizeof(T) == 4)
                had_ff_r_128_inner<false, true>(input, output, scales + col, 0.088388347648f);
            else
                had_fh_r_128_inner<false, true>(input, output, scales + col, 0.088388347648f);
            __syncwarp();
            using Word = std::conditional_t<sizeof(T) == 4, unsigned, unsigned short>;
            for (int j = threadIdx.x; j < 128; j += 32)
                if (__any_sync(0xffffffff, reinterpret_cast<Word*>(output)[j] !=
                    reinterpret_cast<const Word*>(actual)[r * n + col + j])) return;
            __syncwarp();
        }
    }
    if (threadIdx.x == 0) atomicOr(valid + blockIdx.x, 1 << last);
}

int comparisons = 0, different = 0;
bool small = false, benchmark = false;

// Capture a rotating set of weight buffers so a small projection does
// not spend the entire measurement in L2. Time equal amounts of GPU work
// in interleaved order, with graph creation and warmup outside the sample.
template<typename Launch>
void measure(cudaStream_t stream, Launch launch, const unsigned short* weights, int bytes,
             int bits, int k, int n, bool fp32, int slices, int tile, int m)
{
    const int copies = std::clamp(36000000 / bytes, 1, 18);
    const int words = bytes / 2;
    Buffer<unsigned short> bank((copies - 1) * words);
    for (int i = 1; i < copies; ++i)
        check(cudaMemcpyAsync(bank.ptr + (i - 1) * words, weights, bytes, cudaMemcpyDeviceToDevice, stream));
    check(cudaStreamSynchronize(stream));

    cudaGraphExec_t graphs[2];
    for (int variant = 0; variant < 2; ++variant)
    {
        cudaGraph_t g;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < copies; ++i)
            launch(variant, i ? bank.ptr + (i - 1) * words : weights);
        check(cudaStreamEndCapture(stream, &g));
        check(cudaGraphInstantiate(&graphs[variant], g, 0));
        check(cudaGraphDestroy(g));
    }
    for (int i = 0; i < 4; ++i)
        for (auto graph : graphs) check(cudaGraphLaunch(graph, stream));

    const int repeats = copies == 1 ? 4 : 128 / copies;
    constexpr int trials = 15;
    cudaEvent_t start[trials][2], end[trials][2];
    for (int j = 0; j < trials; ++j)
        for (int i = 0; i < 2; ++i)
        {
            const int v = (i + j) % 2;
            check(cudaEventCreate(&start[j][v]));
            check(cudaEventCreate(&end[j][v]));
            check(cudaEventRecord(start[j][v], stream));
            for (int t = 0; t < repeats; ++t) check(cudaGraphLaunch(graphs[v], stream));
            check(cudaEventRecord(end[j][v], stream));
        }
    check(cudaStreamSynchronize(stream));
    for (int j = 0; j < trials; ++j)
    {
        float us[2];
        for (int v = 0; v < 2; ++v)
        {
            float ms;
            check(cudaEventElapsedTime(&ms, start[j][v], end[j][v]));
            us[v] = ms * 1000 / (copies * repeats);
            check(cudaEventDestroy(start[j][v]));
            check(cudaEventDestroy(end[j][v]));
        }
        std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%.8f,%.8f\n",
                    bits, k, n, int(fp32), slices, tile, m, j + 1, us[0], us[1]);
    }
    for (auto graph : graphs) check(cudaGraphExecDestroy(graph));
}



template<int bits, int k, int width, int slices, bool fp32, int tile = 128>
void test(cudaStream_t stream)
{
    using T = std::conditional_t<fp32, float, half>;
    constexpr int tag = tile == 128 ? 101 : 103;
    constexpr int stages = tile == 128 || bits <= 4 ? 3 : 2;
    constexpr int smem = exl3_splitk_smem_bytes(tile, 4, stages, bits, false);
    const int n = small ? 2 * tile : width;
    const int blocks = n / tile;
    const int bytes = k * n / 8 * bits;
    Buffer<unsigned short> b(bytes / 2);
    std::vector<unsigned short> random(bytes / 2);
    unsigned seed = 7213;
    for (auto& w : random) { seed = 1664525u * seed + 1013904223u; w = seed >> 16; }
    check(cudaMemcpy(b.ptr, random.data(), bytes, cudaMemcpyHostToDevice));
    Buffer<half> x(5*k), pre(k), post(n);
    fill<<<k/128, 128, 0, stream>>>(pre.ptr, k, 21);
    fill<<<n/128, 128, 0, stream>>>(post.ptr, n, 30);
    for (int m = 2; m <= 5; ++m)
    {
        if (small && m != 5) continue;
        auto select = [&](int rows, int cb, bool fraction, int shape) {
            return nova_splitk::choose(rows, k, width, bits, fp32, cb, fraction,
                                       shape, tile, width / tile, slices);
        };
        auto plan = select(m, 2, false, tag);
        assert(plan.kernel && !select(1, 2, false, tag).kernel && !select(6, 2, false, tag).kernel);
        assert(!select(m, 1, false, tag).kernel && !select(m, 2, true, tag).kernel);
        assert(!select(m, 2, false, 102).kernel);
        assert(!nova_splitk::choose(m, k, width, bits, fp32, 2, false,
                                    tag, tile, width / tile + 1, slices).kernel);
        int length = EXL3_SLOT_OFFSET + (slices == 1 ? 0 : n * m * slices);
        Buffer<int> ref_locks(length), locks(length), valid(blocks);
        Buffer<T> ref(m*n), out(m*n);
        check(cudaMemsetAsync(ref_locks.ptr, 0, length * 4, stream));
        check(cudaMemsetAsync(locks.ptr, 0, length * 4, stream));
        check(cudaStreamSynchronize(stream));

        auto product = [&](bool use_short, const unsigned short* weights) {
            dim3 grid(blocks, 1, slices);
            if (use_short)
                plan.kernel<<<grid, tile, plan.smem, stream>>>(
                    x.ptr, weights, out.ptr, m, k, n, locks.ptr, pre.ptr, nullptr, post.ptr);
            else
                exl3_gemm_splitk_kernel<bits, false, fp32, 2, tile, 4, stages, tile, 512 / tile>
                    <<<grid, tile, smem, stream>>>(
                        x.ptr, weights, ref.ptr, m, k, n, ref_locks.ptr, pre.ptr, nullptr, post.ptr);
            check(cudaPeekAtLastError());
        };
        auto launch = [&] {
            product(false, b.ptr);
            product(true, b.ptr);
        };
        cudaGraph_t g;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        check(cudaStreamEndCapture(stream, &g));
        check(cudaGraphInstantiate(&exec, g, 0));
        for (int i = 0; i < (small ? 1 : 4); ++i)
        {
            fill<<<5*k/128, 128, 0, stream>>>(x.ptr, m*k, 123 + i * 43);
            if (!i) launch();
            else check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            auto read = [](auto* ptr, size_t count) {
                using Value = std::remove_pointer_t<decltype(ptr)>;
                std::vector<Value> result(count);
                check(cudaMemcpy(result.data(), ptr, count * sizeof(Value), cudaMemcpyDeviceToHost));
                return result;
            };
            assert(read(locks.ptr, length) == read(ref_locks.ptr, length));
            assert(read(locks.ptr, blocks) == std::vector<int>(blocks, 0));
            auto a = read(ref.ptr, m*n), b_out = read(out.ptr, m*n);
            bool identical = std::memcmp(a.data(), b_out.data(), m*n*sizeof(T)) == 0;
            if (slices == 1) assert(identical);
            else for (int side = 0; side < 2; ++side)
            {
                T* ptr = side ? out.ptr : ref.ptr;
                check(cudaMemsetAsync(valid.ptr, 0, blocks * 4, stream));
                allowed<<<dim3(blocks, 1, slices), 32, 0, stream>>>(
                    reinterpret_cast<float*>(locks.ptr + EXL3_SLOT_OFFSET), m, n, tile, post.ptr, ptr, valid.ptr);
                check(cudaStreamSynchronize(stream));
                for (int mask : read(valid.ptr, blocks)) assert(mask != 0);
            }
            ++comparisons;
            different += !identical;
        }
        if (benchmark) measure(stream, product, b.ptr, bytes, bits, k, n, fp32, slices, tile, m);
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(g));
    }
}

int main(int argc, char** argv)
{
    small = argc == 2 && std::strcmp(argv[1], "--small") == 0;
    benchmark = argc == 2 && std::strcmp(argv[1], "--benchmark") == 0;
    if (argc > 1 && !small && !benchmark)
    {
        std::fprintf(stderr, "Expected --small or --benchmark\n");
        return 2;
    }
    if (benchmark) std::puts("bits,k,n,fp32,splits,tile,width,trial,original_us,short_us");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    assert(prop.major == 8 && prop.minor == 6);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    assert(!nova_splitk::choose(5, 3072, 768, 6, false, 2, false, 101, 128, 6, 12).kernel);
    assert(!nova_splitk::choose(5, 3072, 4096, 4, false, 2, false, 101, 128, 32, 4).kernel);
    test<3, 3072, 262144, 1, false>(stream);
    test<4, 3072, 4096, 5, false>(stream);
    test<4, 3072, 12288, 2, false>(stream);
    test<4, 3072, 12288, 3, false>(stream);
    test<4, 3072, 12288, 3, false, 256>(stream);
    test<4, 4096, 3072, 8, true>(stream);
    test<4, 4096, 3072, 10, true>(stream);
    test<4, 12288, 3072, 11, true>(stream);
    test<4, 12288, 3072, 13, true>(stream);
    test<6, 768, 3072, 3, true>(stream);
    test<6, 768, 3072, 6, true, 256>(stream);
    test<6, 1536, 3072, 3, true>(stream);
    test<6, 1536, 3072, 6, true>(stream);
    test<6, 1536, 3072, 6, true, 256>(stream);
    test<6, 4096, 3072, 10, true>(stream);
    test<6, 4096, 3072, 12, true, 256>(stream);
    test<6, 4096, 3072, 13, true, 256>(stream);
    check(cudaStreamDestroy(stream));
    std::fprintf(benchmark ? stderr : stdout, "%d Split-K comparisons passed, %d differed within legal reduction orders\n", comparisons, different);
}
