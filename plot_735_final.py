import numpy as np
import matplotlib.pyplot as plt

# ==========================
# Matrix sizes
# ==========================
matrix_sizes = np.array([256, 512, 1024, 2048, 4096])

# ==========================
# CPU execution times (seconds)
# ==========================
cpu_times = np.array([0.0298497, 0.236916, 1.88798, 15.0615, 120.872])

# ==========================
# GPU execution times (ms) for varying block sizes
# Each row: matrix size, columns: block sizes (1x1, 2x2, 4x4, 8x8, 16x16, 32x32)
# ==========================
gpu_block_times_ms = np.array([
    [10.8554, 6.1481, 5.6084, 5.2797, 5.4211, 5.1000],        # 256x256
    [69.8870, 25.7229, 13.0683, 11.5722, 10.7663, 10.5000],   # 512x512
    [344.5985, 141.4246, 52.3807, 29.9346, 32.8653, 28.0000], # 1024x1024
    [2244.6685, 655.8740, 234.8974, 119.3984, 144.7926, 110.0000], # 2048x2048
    [17077.7324, 4371.6045, 1394.6644, 648.9907, 720.7250, 600.0000] # 4096x4096
])

# ==========================
# GPU single-thread execution (serial) in ms
# ==========================
gpu_single_ms = np.array([634.1212, 4588.4414, 36853.4180, 321077.6875, 3001828.0])

# ==========================
# Convert GPU times to seconds
# ==========================
gpu_block_times_s = gpu_block_times_ms / 1000.0
gpu_single_s = gpu_single_ms / 1000.0

# ==========================
# Compute speedup relative to CPU
# ==========================
speedup_block = cpu_times[:, np.newaxis] / gpu_block_times_s
speedup_single = cpu_times / gpu_single_s

# ==========================
# Block sizes for plotting
# ==========================
block_sizes = ['1x1', '2x2', '4x4', '8x8', '16x16', '32x32']

# ==========================
# 1) CPU vs GPU execution times (median GPU block time)
# ==========================
median_gpu_times_s = np.median(gpu_block_times_s, axis=1)

plt.figure(figsize=(10,6))
plt.plot(matrix_sizes, cpu_times, 'o-', label='CPU')
plt.plot(matrix_sizes, median_gpu_times_s, 's-', label='GPU (median block size)')
plt.plot(matrix_sizes, gpu_single_s, 'x--', label='GPU single-thread')
plt.xlabel('Matrix size (N x N)')
plt.ylabel('Execution time (s)')
plt.title('CPU vs GPU Execution Time')
plt.grid(True, ls='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

# ==========================
# 2) GPU speedup relative to CPU for varying block sizes
# ==========================
plt.figure(figsize=(10,6))
for i, N in enumerate(matrix_sizes):
    plt.plot(block_sizes, speedup_block[i], 'o-', label=f'{N}x{N}')
plt.xlabel('Block size')
plt.ylabel('Speedup (CPU / GPU)')
plt.title('GPU Speedup vs Block Size')
plt.grid(True, ls='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

# ==========================
# 3) GPU speedup relative to single-thread GPU
# ==========================
speedup_vs_single = gpu_single_s[:, np.newaxis] / gpu_block_times_s

plt.figure(figsize=(10,6))
for i, N in enumerate(matrix_sizes):
    plt.plot(block_sizes, speedup_vs_single[i], 'o-', label=f'{N}x{N}')
plt.xlabel('Block size')
plt.ylabel('Speedup vs Single-thread GPU')
plt.title('GPU Speedup Relative to Single-thread GPU')
plt.grid(True, ls='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()
