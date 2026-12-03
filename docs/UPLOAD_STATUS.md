# Upload status — 2026-12-03

This GitHub repository was populated through the connected GitHub API.

- **204 UTF-8 files**: source code, scripts, Markdown reports, experiment JSON/logs, manifests.
- **1 original PNG architecture diagram**.
- **55 model checkpoints** (`.pt`) successfully uploaded.
- **11 original experiment ZIP snapshots** uploaded.
- **271 of 275 files** from the local archive are now present.

## Four remaining large binary files

The GitHub connector failed while transferring these large payloads (HTTP/2 transport error); these artifacts **have not been committed**:

| Missing file | SHA-256 |
| --- | --- |
| `experiments/vanilla_spectral_scaleup_20261203/runs_large/spectral_text_c512_d256_seed42.pt` | `1900ef9c96a7fb14be27509d458fb8472c5efb43e6c6dbb25c4bd179da01a2c1` |
| `experiments/vanilla_spectral_scaleup_20261203/runs_large/transformer_text_c512_d256_seed42.pt` | `7ad29dfe2dc11fb571d2f9bf75488d1c767fd04133087b580dd023588f4eb7cf` |
| `releases/spectral_token_readout_lab_20261203.zip` | `5c4e4b0d3c6ccfed89843be41a01b30591c158c64f725f9f3f1f75257a8b6103` |
| `releases/vanilla_spectral_scaleup_20261203.zip` | `bdeb369ccb498055695e3d3c899170fe06b530e8aed823299c5e4a1fa19a1273` |

These four are included in the complete archive provided in the original ChatGPT session. To finish uploading, clone the repository on a machine with GitHub access and run `scripts/complete_missing_upload.ps1 -ArchivePath <absolute-path-to-full-archive.zip>`.

The generated research results are exploratory: CPU microbenchmarks and toy language/copy/retrieval tasks **do not** establish that Spectral Burst is a production-ready language model or better than a quality-matched Transformer.
