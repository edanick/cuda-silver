# cuda library notes

Silver GPU acceleration library in Silver. Read the repository root
`AGENTS.md` and `DO_NOT_MENTION_REFERENCES.md` first.

- Build `cuda.srp` -> `cuda.qs`. CPU backend `cpu` has no GPU dependency.
- GPU backend binds the GPU compute driver through `nativeModules`
  (`cudaNative` -> `nvcuda.dll` / `libcuda.so.1`); kernels are embedded PTX
  (`kernels/*.ptx`) compiled by the driver. No C wrapper, no upstream names.
- Public names are generic (`DeviceTensor`, `CpuTensor`, `Gpu`, `Stream`,
  `Kernel`, `GpuContext`, `GpuException`); `nvcuda.dll`/`cuInit` name the
  actual driver target only.
- `cpu_checks.srp` is verified; `gpu_checks.srp` needs a GPU device.
- `references/` is read-only upstream study material; never copy its names
  into Silver-owned identifiers.
