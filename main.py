def main():
    print("Hello from proj-uv-example!")


if __name__ == "__main__":
    main()
import time

import torch



device = "cuda"

size = 2000

n_warmup = 10

n_iter = 50



# CPUテンソルを用意

a_cpu = torch.rand(size, size)

b_cpu = torch.rand(size, size)



# GPUテンソルを用意：CPUテンソルをdevice(cuda)=GPUに転送

a_gpu = a_cpu.to(device)

b_gpu = b_cpu.to(device)



# warmup

for _ in range(n_warmup):

    torch.matmul(a_gpu, b_gpu)



# 計測用の同期

torch.cuda.synchronize()



# CPU benchmark

start = time.perf_counter()

for _ in range(n_iter):

    # CPUのテンソルを計算

    torch.matmul(a_cpu, b_cpu)

cpu_time = (time.perf_counter() - start) / n_iter



# GPU benchmark

start = time.perf_counter()

for _ in range(n_iter):

    # GPUのテンソルを計算

    torch.matmul(a_gpu, b_gpu)



# 計測用の同期

torch.cuda.synchronize()

gpu_time = (time.perf_counter() - start) / n_iter



print(f"CPU avg: {cpu_time:.6f} sec")

print(f"GPU avg: {gpu_time:.6f} sec")