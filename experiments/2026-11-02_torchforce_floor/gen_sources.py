"""Generate CudaTorchKernelSources.{h,cpp} as platforms/cuda/EncodeCUDAFiles.cmake does (one C string per kernels/*.cu)."""
import glob, os, sys
src, out = sys.argv[1], sys.argv[2]
decl, defs = [], []
for f in sorted(glob.glob(os.path.join(src, "src", "kernels", "*.cu"))):
    name = os.path.basename(f)[:-3]
    body = open(f).read().replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n"')
    decl.append(f"static const std::string {name};")
    defs.append(f'const string CudaTorchKernelSources::{name} = "{body}";')
cpp = open(os.path.join(src, "src", "CudaTorchKernelSources.cpp.in")).read()
open(os.path.join(out, "CudaTorchKernelSources.cpp"), "w").write(cpp + "\n".join(defs) + "\n")
h = open(os.path.join(src, "src", "CudaTorchKernelSources.h.in")).read().replace("@CUDA_FILE_DECLARATIONS@", "\n".join(decl))
open(os.path.join(out, "CudaTorchKernelSources.h"), "w").write(h)
