#include <cuda.h>
#include <cuda_runtime.h>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

static void checkCudaDriver(CUresult res, const char* what) {
    if (res != CUDA_SUCCESS) {
        const char* err_str = nullptr;
        cuGetErrorString(res, &err_str);
        std::cerr << "[DriverAPI] " << what << " failed: "
                  << (err_str ? err_str : "Unknown error") << " (code " << int(res) << ")\n";
        std::exit(EXIT_FAILURE);
    }
}

static void checkCudaRuntime(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::cerr << "[RuntimeAPI] " << what << " failed: "
                  << cudaGetErrorString(err) << " (code " << int(err) << ")\n";
        std::exit(EXIT_FAILURE);
    }
}

__global__ void vectorAddKernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

__global__ void scaleKernel(float* data, float factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] *= factor;
    }
}

int main() {
    // 1) Driver API: Initialization and Device Information.
    checkCudaDriver(cuInit(0), "cuInit");

    int count = 0;
    checkCudaDriver(cuDeviceGetCount(&count), "cuDeviceGetCount");
    std::cout << "Detected CUDA devices: " << count << "\n";
    if (count <= 0) {
        std::cerr << "No CUDA device found.\n";
        return EXIT_FAILURE;
    }

    CUdevice dev;
    checkCudaDriver(cuDeviceGet(&dev, 0), "cuDeviceGet(0)");

    char name[256] = {0};
    checkCudaDriver(cuDeviceGetName(name, sizeof(name), dev), "cuDeviceGetName");
    int major = 0, minor = 0;
    checkCudaDriver(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev),
                    "cuDeviceGetAttribute(MAJOR)");
    checkCudaDriver(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev),
                    "cuDeviceGetAttribute(MINOR)");

    size_t total_mem = 0;
#if CUDART_VERSION >= 11000
    checkCudaDriver(cuDeviceTotalMem(&total_mem, dev), "cuDeviceTotalMem");
#else
    checkCudaDriver(cuDeviceTotalMem(&total_mem, dev), "cuDeviceTotalMem");
#endif

    std::cout << "Using device 0: " << name
              << " | Compute Capability: " << major << "." << minor
              << " | Global memory: " << (total_mem / (1024.0 * 1024.0)) << " MB\n";

    // 2) Runtime API: Select Device
    checkCudaRuntime(cudaSetDevice(0), "cudaSetDevice");

    // 3) VRAM Allocation & Vector Add Kernel
    const int N = 1 << 20;  // 1M elements
    const size_t bytes = N * sizeof(float);

    std::vector<float> h_a(N), h_b(N), h_c(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i) * 0.001f;
        h_b[i] = static_cast<float>(i) * 0.002f;
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    checkCudaRuntime(cudaMalloc(&d_a, bytes), "cudaMalloc(d_a)");
    checkCudaRuntime(cudaMalloc(&d_b, bytes), "cudaMalloc(d_b)");
    checkCudaRuntime(cudaMalloc(&d_c, bytes), "cudaMalloc(d_c)");

    checkCudaRuntime(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D (a)");
    checkCudaRuntime(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D (b)");

    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    vectorAddKernel<<<grid, block>>>(d_a, d_b, d_c, N);
    checkCudaRuntime(cudaGetLastError(), "kernel launch (vectorAddKernel)");
    checkCudaRuntime(cudaDeviceSynchronize(), "cudaDeviceSynchronize (vectorAddKernel)");

    checkCudaRuntime(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H (c)");

    // Check
    double max_abs_err = 0.0;
    for (int i = 0; i < N; ++i) {
        float expected = h_a[i] + h_b[i];
        max_abs_err = std::max(max_abs_err, static_cast<double>(std::abs(h_c[i] - expected)));
    }
    std::cout << "VectorAdd max abs error: " << max_abs_err << "\n";
    if (max_abs_err > 1e-6) {
        std::cerr << "VectorAdd validation failed.\n";
        return EXIT_FAILURE;
    } else {
        std::cout << "VectorAdd validation passed.\n";
    }

    // 4) Unified Memory
    float* u_data = nullptr;
    checkCudaRuntime(cudaMallocManaged(&u_data, bytes), "cudaMallocManaged(u_data)");
    for (int i = 0; i < N; ++i) u_data[i] = 1.0f;

    scaleKernel<<<grid, block>>>(u_data, 2.5f, N);
    checkCudaRuntime(cudaGetLastError(), "kernel launch (scaleKernel)");
    checkCudaRuntime(cudaDeviceSynchronize(), "cudaDeviceSynchronize (scaleKernel)");

    // Check
    bool ok = true;
    for (int i = 0; i < 10; ++i) {
        if (std::abs(u_data[i] - 2.5f) > 1e-6) { ok = false; break; }
    }
    std::cout << "Unified Memory check: " << (ok ? "OK" : "FAILED") << "\n";
    if (!ok) return EXIT_FAILURE;

    // Release
    checkCudaRuntime(cudaFree(u_data), "cudaFree(u_data)");
    checkCudaRuntime(cudaFree(d_c), "cudaFree(d_c)");
    checkCudaRuntime(cudaFree(d_b), "cudaFree(d_b)");
    checkCudaRuntime(cudaFree(d_a), "cudaFree(d_a)");

    std::cout << "CUDA smoke test completed successfully.\n";
    return EXIT_SUCCESS;
}
