
import torch
import time
import csv

if not torch.cuda.is_available():
    print("CUDA GPU is not available!")
    exit()

print("GPU:", torch.cuda.get_device_name(0))
print("CPU threads:", torch.get_num_threads())

sizes = [128, 256, 512, 1024]
repeats = 20
warmups = 5

results = []

for N in sizes:

    print("\n------------------------------")
    print("Matrix size:", N, "x", N)

    torch.manual_seed(42)

    A = torch.rand(N, N, dtype=torch.float32)
    B = torch.rand(N, N, dtype=torch.float32)

    # CPU warm-up
    for _ in range(warmups):
        C_cpu = torch.mm(A, B)

    # CPU benchmark
    cpu_times = []

    for _ in range(repeats):
        start = time.perf_counter()
        C_cpu = torch.mm(A, B)
        end = time.perf_counter()

        cpu_times.append((end - start) * 1000)

    cpu_avg = sum(cpu_times) / repeats

    # Transfer matrices to GPU
    A_gpu = A.cuda()
    B_gpu = B.cuda()

    # GPU warm-up
    for _ in range(warmups):
        C_gpu = torch.mm(A_gpu, B_gpu)

    torch.cuda.synchronize()

    # GPU computation benchmark
    gpu_times = []

    for _ in range(repeats):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        C_gpu = torch.mm(A_gpu, B_gpu)
        end_event.record()

        end_event.synchronize()
        gpu_times.append(start_event.elapsed_time(end_event))

    gpu_avg = sum(gpu_times) / repeats

    # GPU total time including data transfer
    total_times = []

    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()

        A_temp = A.cuda()
        B_temp = B.cuda()
        C_temp = torch.mm(A_temp, B_temp)
        C_result = C_temp.cpu()

        torch.cuda.synchronize()
        end = time.perf_counter()

        total_times.append((end - start) * 1000)

    total_avg = sum(total_times) / repeats

    # Check correctness
    correct = torch.allclose(
        C_cpu, C_gpu.cpu(), rtol=1e-4, atol=1e-4
    )

    # Calculate speedup
    compute_speedup = cpu_avg / gpu_avg
    total_speedup = cpu_avg / total_avg

    print("CPU average:", round(cpu_avg, 4), "ms")
    print("GPU compute:", round(gpu_avg, 4), "ms")
    print("GPU total:", round(total_avg, 4), "ms")
    print("Compute speedup:", round(compute_speedup, 4))
    print("Total speedup:", round(total_speedup, 4))
    print("Results correct:", correct)

    results.append([
        N,
        round(cpu_avg, 4),
        round(gpu_avg, 4),
        round(total_avg, 4),
        round(compute_speedup, 4),
        round(total_speedup, 4),
        correct
    ])

# Save results
with open("results_final.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Matrix Size",
        "CPU Time (ms)",
        "GPU Compute (ms)",
        "GPU Total (ms)",
        "Compute Speedup",
        "Total Speedup",
        "Correct"
    ])

    writer.writerows(results)

print("\nFinal results saved in results_final.csv")
