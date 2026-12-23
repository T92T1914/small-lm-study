# Environment record

Every results file in `results/` holds an `environment` object written by `slm.envrecord.environment_record()`. A throughput, a loss or a benchmark score depends on the card, the driver, the library versions and the attention kernel that ran, so the record keeps them beside the number. `slm.envrecord.write_results()` adds the record, validates the document and refuses to overwrite an existing file. `tests/test_results_schema.py` validates every JSON file under `results/` on each test run.

`python -m slm.envrecord` prints the record for the current machine.

## Fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Version of this field list, 1 today |
| `recorded_at` | UTC time the record was taken |
| `revision`, `revision_dirty` | Full commit hash of the checkout, and whether tracked files differed from it |
| `python`, `os`, `platform` | Python version, the operating system string, and `native-windows`, `wsl2`, `linux` or `other` |
| `torch`, `triton`, `cuda`, `cudnn` | Library versions. `cuda` is the CUDA version torch was built with, and `cudnn` the integer torch reports, such as 92600 for 9.26 |
| `device`, `gpu`, `driver`, `compute_capability` | `cuda` or `cpu`, then the card name, the driver version from `nvidia-smi` and the compute capability |
| `clocks_mhz` | Current and maximum SM and memory clocks from `nvidia-smi` when the record was taken |
| `power_limit_w` | Board power limit in watts |
| `fp32_matmul_precision` | `torch.backends.cuda.matmul.fp32_precision`, which decides whether float32 matrix multiplications may use TF32 |
| `triton_fp_fusion` | The `TRITON_DEFAULT_FP_FUSION` environment variable, or null when unset. Triton 3.9 fuses floating point multiply and add by default when it is unset and plans to stop in 3.10 |
| `attention_backend`, `attention_probe` | The `scaled_dot_product_attention` kernel that ran, and the device, dtype and shape it ran on |
| `peak_memory_bytes` | Peak memory torch allocated on the GPU during the run |

GPU fields may be null only when `device` is `cpu`. The schema test rejects a CUDA record with any of them missing.

## How the attention backend is read

PyTorch picks one of several kernels for `scaled_dot_product_attention` from the device, dtype, shape and build: FlashAttention, memory efficient attention, cuDNN attention or the plain math path. `detect_attention_backend()` runs one causal attention call under the PyTorch profiler and reads which kernel op executed, so the record holds what ran and not what was expected. The probe uses GPT-2 124M's attention shape (12 heads of 64 over 1024 positions) and bfloat16 on the GPU unless a run passes its own. A GPU test checks that the profiler reading agrees with the dispatcher's own choice, `torch._fused_sdp_choice`, in bfloat16 and float32.

On the study machine at revision `4267e9b` (native Windows 11, torch 2.15.0 built for CUDA 13.2, driver 621.47), the probe read `flash` in bfloat16 and `efficient` in float32. Older native Windows builds of torch shipped without the FlashAttention kernel ([PyTorch forums, 2024](https://discuss.pytorch.org/t/flash-attention-compilation-warning/196692)), so the backend is recorded per run and not assumed.

## Limits

Clocks are read once, when the record is taken, and do not describe the clocks during a run. Peak memory counts what torch's allocator handed out, not what the driver reserved. `revision_dirty` ignores untracked files.
