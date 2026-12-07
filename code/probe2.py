import inspect

import torch

print(inspect.signature(torch.cuda._compile_kernel))
src = r'''
extern "C" __global__ void axpy(float* y, const float* x, float a, double b, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x; if(i<n) y[i] += a*x[i] + (float)b;
}'''
k = torch.cuda._compile_kernel(src, "axpy")
print(type(k), [m for m in dir(k) if not m.startswith("__")])
print(inspect.signature(k.__call__))
y = torch.zeros(4, device="cuda")
x = torch.ones(4, device="cuda")
try:
    k(grid=(1, 1, 1), block=(4, 1, 1), args=[y, x, 2.0, 0.5, 4])
    torch.cuda.synchronize()
    print("float arg ->", y.tolist(), "(2.5 if float->float, double->double)")
except Exception as e:
    print("ERR", repr(e))
import time
t = time.perf_counter()
for _ in range(2000):
    k(grid=(1, 1, 1), block=(4, 1, 1), args=[y, x, 2.0, 0.5, 4])
torch.cuda.synchronize()
print("launch overhead us:", (time.perf_counter() - t) / 2000 * 1e6)
print(inspect.getsource(type(k).__call__)[:3000])
