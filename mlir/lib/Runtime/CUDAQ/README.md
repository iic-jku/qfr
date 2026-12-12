# Run CUDA-Q kernels on QDMI devices

To sample a kernel with the CUDA-Q 0.17 Python wheel, follow the
[QDMI guide](../../../../docs/qdmi/index.md#sample-a-cuda-q-kernel).
The Python endpoint works without a native CUDA-Q build.

## Build the native target for nvq++

A CUDA-Q distribution can include `qdmi` as a native target. Its QPU exports the
specialized kernel as Quake. MQT Core compiles it for the selected device,
submits the job and decodes the measurements.

For a CUDA-Q checkout that includes the QDMI adapter, add
`-DCUDAQ_ENABLE_QDMI_BACKEND=ON` and `-DCUDAQ_MQT_CORE_SOURCE_DIR="$mqt_core"`
to your usual CUDA-Q configuration. Set `mqt_core` to this checkout.

You can also use the adapter with the CUDA-Q 0.17.0 release source. Set
`qdmi_adapter` to the directory containing the QPU and its target descriptor
(`runtime/cudaq/platform/qdmi` in the CUDA-Q integration checkout).

```sh
cmake -S "$cudaq_source" -B "$cudaq_build" \
  -DCUDAQ_EXTERNAL_PROJECTS=qdmi \
  -DCUDAQ_EXTERNAL_QDMI_SOURCE_DIR="$qdmi_adapter" \
  -DCUDAQ_MQT_CORE_SOURCE_DIR="$mqt_core"
cmake --build "$cudaq_build" --target cudaq-qdmi-qpu nvq++
```

The adapter builds MQT Core with its own LLVM/MLIR toolchain. Set
`CUDAQ_MQT_CORE_TOOLCHAIN_FILE` if CMake needs help locating that toolchain.
CUDA-Q installs the bridge, the QDMI driver and the DDSIM device together in
`lib/mqt-qdmi`.

With the resulting toolchain on your path, save this kernel as `bell.cpp`.

```cpp
#include <cudaq.h>

int main() {
  auto bell = []() __qpu__ {
    cudaq::qvector q(2);
    h(q[0]);
    x<cudaq::ctrl>(q[0], q[1]);
    mz(q);
  };
  cudaq::sample(bell).dump();
}
```

Compile and run the kernel on DDSIM. The two possible outcomes are `00` and
`11`.

```sh
nvq++ --target qdmi --qdmi-device mqt.ddsim.default bell.cpp -o bell
./bell
```

The native target supports sampling, observable estimation and asynchronous
results in the process that submitted the job. A saved QDMI future cannot be
reopened. To use the native target from Python, install a CUDA-Q Python build
that includes the adapter and call
`cudaq.set_target("qdmi", device="mqt.ddsim.default")`.
