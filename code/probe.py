import subprocess
import sys

import torch

print(sys.version)
print("torch", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print("has _compile_kernel:", hasattr(torch.cuda, "_compile_kernel"))
src = r'''
extern "C" __global__ void addone(float* a, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x; if(i<n) a[i] += 1.f;
}'''
try:
    k = torch.cuda._compile_kernel(src, "addone")
    a = torch.zeros(8, device="cuda")
    k(grid=(1, 1, 1), block=(8, 1, 1), args=[a, 8])
    torch.cuda.synchronize()
    print("NVRTC via torch ok:", a.tolist())
except Exception as e:
    print("compile_kernel ERR", repr(e))
r = subprocess.run('py -0p', shell=True, capture_output=True, text=True)
print("py launcher:", r.stdout, r.stderr)
r = subprocess.run(r'"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -all -property installationPath',
                   shell=True, capture_output=True, text=True)
print("vswhere:", r.stdout.strip(), r.stderr.strip()[:200])
print("free/total GB:", [x / 1e9 for x in torch.cuda.mem_get_info()])
