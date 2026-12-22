# `ovt_ml` — Pure C++20 Tensor & Neural Network Library

Zero-dependency C++20 CPU tensor, layer, loss, optimizer, and weight serialization library for `overtone`.

## Components (`namespace overtone::ml`)

- **`tensor.h`**: Contiguous 4D NCHW `Tensor` (`data` and paired `grad` buffers) and named `Parameter`.
- **`layers.h`**:
  - `Linear`: dense layer accepting `[N, C, H, W]` flattened per sample -> `[N, out, 1, 1]`, deterministic He/Xavier initialization.
  - `Conv2d`: NCHW 2D cross-correlation with square kernel, configurable `stride`/`padding`, deterministic He initialization.
  - `MaxPool2d2x2`: 2x2 stride-2 max pooling (odd sizes floored) with argmax routing in `Backward`.
  - `Upsample2dNearest`: 2x or explicit `(target_h, target_w)` nearest-neighbor upsampling for odd spectrogram skip alignment, with summed-gradient `Backward`.
  - `ConcatChannels` / `SplitChannelsGrad`: U-Net channel concatenation and adjoint gradient splitting.
  - Activations: `ReLu`, `LeakyReLu(alpha)`, `Sigmoid`, `Tanh`.
  - Parameterized layers expose `std::vector<Parameter*> Parameters()`.
- **`losses.h`**: `MseLoss`, `L1Loss`, `BinaryCrossEntropyLoss`, and numerically stable `BinaryCrossEntropyWithLogitsLoss`.
- **`optimizer.h`**: `AdamOptimizer` with `AdamConfig`, global L2 gradient clipping, bias correction, and decoupled weight decay (AdamW).
- **`serialization.h`**: `SaveWeights` / `LoadWeights` using the little-endian `OVTMLW01` binary format with magic, version, count, name, and NCHW shape validation.

## Gradient Convention

- Layer `Backward(d_out)` returns a `Tensor` whose `.data` holds `dL/d_input`, and accumulates `dL/d_param` into each `Parameter::value.grad`.
- Loss functions write `dL/d_pred` into `d_pred.data`.
- `SplitChannelsGrad` writes `dL/d_a` and `dL/d_b` into `d_a.data` and `d_b.data`.

## Standalone Build & Tests

```powershell
cmake -S modules/ml -B modules/ml/build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build modules/ml/build -j 4
ctest --test-dir modules/ml/build --output-on-failure
```
