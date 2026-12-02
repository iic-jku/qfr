# Run CUDA-Q kernels on QDMI devices

For Python, install `mqt-core[cudaq]` and select a device with
`mqt.core.plugins.cudaq.set_target("mqt.ddsim.default")`. This works with the
CUDA-Q 0.17 wheel. The
[QDMI guide](../../../../docs/qdmi/index.md#sample-a-cuda-q-kernel) shows how to
sample a kernel.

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
CUDA-Q's runtime installation includes the bridge in this directory, the QDMI
driver and the DDSIM device.

With the resulting toolchain on your path, compile and run a kernel on DDSIM.

```sh
nvq++ --target qdmi --qdmi-device mqt.ddsim.default bell.cpp -o bell
./bell
```

Use the same target from Python with
`cudaq.set_target("qdmi", device="mqt.ddsim.default")`. The native target
supports sampling, observable estimation and live asynchronous results.
Reopening a saved QDMI future requires support in CUDA-Q's future loader.
