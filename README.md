# CPU vs GPU: Matrix Multiplication Benchmark

## Project Overview

This project compares CPU and GPU performance when performing matrix multiplication with different matrix sizes.

The main purpose is to investigate how increasing the size of input matrices affects GPU performance compared to CPU performance.

## Research Question

Does increasing matrix size improve the performance advantage of GPU over CPU in matrix multiplication? Is GPU also faster for small matrices?

## Hardware Specifications

The experiment was performed on the following laptop:

- **CPU:** Intel Core i5-11400H
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU
- **Operating System:** Windows 11

## Software and Tools

- Python 3.14.10
- PyTorch
- CUDA
- CSV for storing experimental results

## Experimental Method

Matrix multiplication was performed using four different square matrix sizes:

- 128 × 128
- 256 × 256
- 512 × 512
- 1024 × 1024

The data type used was `float32`.

For each matrix size:

- 5 warm-up iterations were performed.
- 20 measurement iterations were performed.
- Average execution times were calculated.

Three execution times were measured:

1. **CPU Time:** Time required for matrix multiplication on the CPU.
2. **GPU Compute Time:** Time required only for computation on the GPU.
3. **GPU Total Time:** Total GPU execution time, including data transfer to the GPU, computation, and transferring the result back to the CPU.

The correctness of CPU and GPU results was also checked using `torch.allclose()`.

## Experimental Results

| Matrix Size | CPU Time (ms) | GPU Compute (ms) | GPU Total (ms) | Compute Speedup | Total Speedup | Correct |
|---|---:|---:|---:|---:|---:|---|
| 128 × 128 | 0.0158 | 0.0500 | 0.1429 | 0.3162 | 0.1106 | True |
| 256 × 256 | 0.1397 | 0.0515 | 0.2569 | 2.7097 | 0.5436 | True |
| 512 × 512 | 0.4375 | 0.1226 | 0.6993 | 3.5702 | 0.6257 | True |
| 1024 × 1024 | 3.4107 | 0.6066 | 2.1752 | 5.6222 | 1.5680 | True |

## Results Analysis

The experimental results show that GPU performance depends on matrix size.

For the smallest matrix (128 × 128), CPU execution was faster than GPU execution.

For matrix sizes of 256 × 256 and 512 × 512, GPU computation was faster when only computation time was considered. However, after including data transfer time, CPU performance was still better.

For the largest matrix (1024 × 1024), GPU was faster even when data transfer time was included.

The GPU achieved approximately **5.62 times** the CPU performance in computation-only measurements and approximately **1.57 times** the CPU performance in total execution time for the largest matrix.

## Conclusion

The results support the hypothesis that GPU advantages become more noticeable as matrix size increases.

However, data transfer overhead can reduce the GPU's overall performance advantage, especially for small and medium-sized matrices.

Therefore, GPU is not necessarily faster than CPU for every workload. The size of the data and the cost of data transfer are important factors when choosing between CPU and GPU.

## How to Run

1. Install Python.
2. Install a CUDA-compatible version of PyTorch for your NVIDIA GPU.
3. Make sure CUDA is available in PyTorch.
4. Run the benchmark:

```bash
py benchmark.py
```

The experimental results will be saved in:

```text
results_final.csv
```

## Repository Files

- `benchmark.py`: Python code used to perform the experiment.
- `results_final.csv`: Final experimental results.

## Note

All reported measurements are based on the hardware and software environment described above. Execution times may vary on other systems.
