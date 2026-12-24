# Environment record

Every results file in `results/` holds an `environment` object written by `slm.envrecord.environment_record()`. A throughput, a loss or a benchmark score depends on the card, the driver, the library versions and the attention kernel that ran, so the record keeps them beside the number. A run takes the record when it starts and passes its peak memory before writing. `slm.envrecord.write_results()` requires the record, validates the document, refuses NaN and infinity, serializes everything before it opens the file and refuses to overwrite an existing one. `tests/test_results_schema.py` validates every JSON file under `results/` on each test run. A training results file from a run on the card must also name, in its own record and in every segment's record, the platform that `PROTOCOL.md` fixed at the file's revision, which since amendment 1 is `native-windows`.

`python -m slm.envrecord` prints the record for the current machine. Its peak memory is that of the printing process, so the printed record is for reading, not for a results file.

## Fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Version of this field list, 1 today |
| `recorded_at` | UTC time the record was taken |
| `revision`, `revision_dirty` | Full commit hash of the checkout, and whether tracked files differed from it |
| `protocol_sha256` | SHA-256 of `PROTOCOL.md` with LF line endings. The schema test requires it to equal the hash of `PROTOCOL.md` committed at `revision` |
| `python`, `os`, `platform` | Python version, the operating system string, and `native-windows`, `wsl2`, `linux` or `other` |
| `torch`, `triton`, `cuda`, `cudnn` | Library versions. `cuda` is the CUDA version torch was built with, and `cudnn` the integer torch reports, such as 92600 for 9.26 |
| `device`, `gpu`, `driver`, `compute_capability` | `cuda` or `cpu`, then the card name, the driver version from `nvidia-smi` and the compute capability |
| `clocks_mhz` | Current and maximum SM and memory clocks from `nvidia-smi` when the record was taken |
| `power_limit_w` | Board power limit in watts |
| `float32_matmul_precision` | `torch.get_float32_matmul_precision()`: `highest` keeps float32 matrix multiplications in full float32, while `high` and `medium` allow TF32 or bfloat16 internally |
| `cuda_matmul_fp32_precision` | `torch.backends.cuda.matmul.fp32_precision`: `ieee`, `tf32`, or `none` when the CUDA setting inherits the global one |
| `triton_fp_fusion` | The `TRITON_DEFAULT_FP_FUSION` environment variable, or null when unset. Triton 3.9 fuses floating point multiply and add by default when it is unset and plans to stop in 3.10 |
| `attention_backend`, `attention_probe` | The `scaled_dot_product_attention` kernel the probe ran: `flash`, `efficient`, `cudnn`, `math` or `cpu_flash`. The probe settings are the device, dtype, shape, causal mask and whether gradients were needed |
| `peak_memory_bytes` | Peak memory torch allocated on the GPU, passed in by the run |

On a CUDA record the schema rejects a null GPU name, driver, CUDA version, cuDNN version, Triton version, compute capability, clock set, power limit, CUDA matmul precision or peak memory. It also requires all four clock values and a positive peak. A boolean never passes where a number is expected.

## How the attention backend is read

PyTorch picks one of several kernels for `scaled_dot_product_attention` from the device, dtype, shape and build: FlashAttention, memory efficient attention, cuDNN attention or the plain math path. `detect_attention_backend()` runs one causal attention call under the PyTorch profiler and reads which kernel op executed. An op it does not know is reported as `unknown`, which fails validation, so a renamed or new kernel cannot pass as a known one. The probe uses GPT-2 124M's attention shape (12 heads of 64 over 1024 positions), bfloat16 on the GPU and inputs that need gradients, unless a run passes its own settings. A GPU test checks that the profiler reading agrees with the dispatcher's own choice, `torch._fused_sdp_choice`, in bfloat16 and float32, and a CPU test checks that the probe reads `math` when only the math kernel is allowed.

On the study machine on December 23, 2026 (native Windows 11, torch 2.15.0 built for CUDA 13.2, driver 621.47), the probe read `flash` in bfloat16 and `efficient` in float32, with and without gradients. Older native Windows builds of torch shipped without the FlashAttention kernel ([PyTorch forums, 2024](https://discuss.pytorch.org/t/flash-attention-compilation-warning/196692)), which is why every run records the kernel instead of assuming one.

## Limits

The probe runs one forward call at batch 1, so a run with a different shape should pass its own settings. Clocks are read once, when the record is taken, and do not describe the clocks during a run. Peak memory counts what torch's allocator handed out, not what the driver reserved. `revision_dirty` ignores untracked files.
