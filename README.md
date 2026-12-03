# cuda — GPU acceleration for Silver

A Silver library that accelerates numeric and neural-network workloads on a
GPU, plus a pure-Silver CPU backend that mirrors the same operation set. It is
written in Silver (`.sr`, shipped as `cuda.qs`) and binds the GPU compute
driver library through Silver's `nativeModules` mechanism. No C wrapper, no
external shared library of our own, and no upstream project names appear in
Silver-owned identifiers.

## Layout

```
cuda.srp                project manifest (type: quicksilver -> cuda.qs)
src/
  cuda.sr               library root
  native.sr             native bindings to the GPU compute driver
  native constants...
  device.sr             device discovery + attributes
  context.sr            GPU context lifecycle
  stream.sr             ordered work queues
  event.sr              timing/ordering events
  kernel.sr             kernel modules + launch marshalling
  tensor.sr             DeviceTensor (dense float64 GPU tensor)
  ops.sr                Gpu accelerator + elementwise ops
  cpu.sr                CpuTensor + CpuOps reference backend
  gpu_exception.sr      GpuException
kernels/
  elementwise.ptx       embedded GPU kernels (elementwise ops)
tests/
  cpu_checks.sr         CPU backend checks (verified on this toolchain)
  gpu_checks.sr         GPU backend checks (needs a GPU device)
references/             upstream study material (read-only; not Silver names)
```

## Building

```
silverc cuda.srp                 # emits cuda.qs
```

Consuming projects list `cuda.qs` under `imports`, declare the GPU driver
native module, and import symbols:

```srp
{
    imports: [ "cuda.qs" ],
    nativeModules: [ { module: "cudaNative", windows: "nvcuda.dll", linux: "libcuda.so.1" } ]
}
```

```silver
import { Gpu } from ops;
import { DeviceTensor } from tensor;
import { CpuTensor } from cpu;
import { CpuOps } from cpu;
```

## GPU backend

```silver
string ptx = readString("kernels/elementwise.ptx");   // kernels/elementwise.ptx

if (gpuAvailable()) {
    Gpu gpu = Gpu.open(ptx);                            // first device + default stream
    DeviceTensor a = gpu.fromFlatShaped([1.0, 2.0, 3.0, 4.0], 2, 2);
    DeviceTensor b = gpu.fromFlatShaped([1.0, 0.0, 0.0, 1.0], 2, 2);

    DeviceTensor c = gpu.add(a, b);                     // elementwise on device
    DeviceTensor d = gpu.scale(c, 2.0);
    DeviceTensor e = gpu.relu(d);
    DeviceTensor f = gpu.sigmoid(e);

    float64[] result = f.toFlat();                      // synchronize + download
    // ...
    gpu.synchronize();
    gpu.close();
}
```

### Operation set

- Elementwise binary: `add`, `subtract`, `multiply`, `divide`
- Scalar: `addScalar`, `scale`
- Activations: `relu`, `sigmoid`, `tanh`, `exp`
- `fill`, tensor creation (`zeros`, `allocate`, `fromFlat`, `fromFlatShaped`,
  `fromRows`), host<->device transfer (`uploadFlat`, `toFlat`, `toRows`),
  `synchronize`, `close`
- `DeviceTensor` exposes `shape`, `rank`, `elementCount`, `rowCount`,
  `columnCount`, `nativePointer`, `stream`
- `GpuContext`, `Stream`, `Event`, `KernelModule`, `Kernel`, `KernelArgument`
  for custom kernels; `Kernel.launch1D` / `Kernel.launch`
- GPU `matmul` / `transpose` / reductions are provided by the CPU reference
  (`CpuOps`) for validation; GPU kernels can be added through `KernelModule`

## CPU backend

`CpuTensor` + `CpuOps` mirror the GPU operation set on plain `float64`, with
no GPU required. Use it as a reference and fallback:

```silver
CpuTensor a = CpuTensor.fromFlat([1.0, 2.0, 3.0, 4.0], [2, 2]);
CpuTensor b = CpuOps.matmul(a, CpuOps.transpose(a));
float64 total = CpuOps.sum(b);
```

CPU ops: `add`, `subtract`, `multiply`, `divide`, `addScalar`, `scale`,
`relu`, `sigmoid`, `tanh`, `exp`, `fill`, `matmul`, `transpose`, `sum`,
`mean`, `softmaxRows`.

## Working with the numeric core

`ndarray.Matrix` is `float64`, row-major. `DeviceTensor.fromRows` uploads a
`float64[][]`; `CpuTensor.fromRows` reads one; `toRows`/`toFlat` convert
back. `ndarray.Matrix` interop is a thin adapter at the call site.

## Requirements

- Silver 0.7.x with `nativeModules` + `nativememory` + `win32.msvcrt.memcpy`
- A GPU compute driver exposing the CUDA-style driver API
  (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux). No CUDA toolkit is
  required: kernels are embedded PTX compiled by the driver at load time.
- The CPU backend needs no GPU.

## Note on GPU targets

This library targets CUDA-style GPU acceleration. Where the surrounding
repository policy prefers a particular GPU target, choose the native module
file accordingly; nothing in the Silver API names a specific vendor.
