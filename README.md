# ionis-cuda

CUDA signature embedding engine for the IONIS project.

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![COPR](https://img.shields.io/badge/COPR-ki7mt%2Fionis--ai-blue)](https://copr.fedorainfracloud.org/coprs/ki7mt/ionis-ai/)
[![Platform: EL9](https://img.shields.io/badge/Platform-EL9-green.svg)](https://rockylinux.org/)

## Overview

Generates float4 embeddings from WSPR spot data and solar indices using CUDA kernels on NVIDIA GPUs.

```
Pipeline:  wspr.bronze + solar.bronze  ──▶  bulk-processor (CUDA)  ──▶  (destination table)
Hardware:  RTX PRO 6000 (96 GB VRAM) — single-pass processing
Wall time: ~45 min (historical, on the pipeline's former tables)
```

> ### Not part of the current IONIS pipeline
>
> `bulk-processor` wrote its embeddings to an earlier `wspr.silver` table, which was dropped on 2026-09-22.
> **Today's `wspr.silver` is a different table:** the cleaned WSPR reports, built with SQL in
> [ionis-core](https://github.com/IONIS-AI/ionis-core) in December 2026. This tool's output table is still
> hard-coded as `wspr.silver`, so **do not run it against a database that holds the current one.**
> `solar.bronze`, one of its two inputs, was retired on 2026-09-22 as well.
>
> The engine is kept, but one input is gone, and it has no output table or consumer of its own.
> `sql/01-model_features.sql` keeps the original schema for reference and creates nothing.
>
> Every current table is defined in the
> [IONIS Data Spec](https://github.com/IONIS-AI/ionis-core/blob/main/docs/IONIS-DATA-SPEC-TABLES.md).

## Components

| Component | Description |
|-----------|-------------|
| `bulk-processor` | Main CUDA embedding generator — reads ClickHouse, writes float4 embeddings. **No destination table at present — see above.** |
| `wspr-cuda-check` | Quick GPU capability check utility |
| `src/cuda/` | CUDA kernels for embedding computation |
| `src/engine/` | Processing engine and batch orchestration |
| `src/io/` | ClickHouse I/O with Maidenhead grid conversion |

## Requirements

- NVIDIA GPU with sufficient VRAM (tested on RTX PRO 6000, 96 GB)
- CUDA 12.8+ toolkit
- NVIDIA driver 570+
- CMake 3.28+
- ClickHouse with `wspr.bronze` and the retired `solar.bronze`

## Building

```bash
cd build/cmake
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build

# Or use the top-level Makefile
make all
```

## Usage

```bash
# Run the bulk processor (historical: see the note above)
bulk-processor --host <clickhouse-host>

# Environment variable override
CH_HOST=<clickhouse-host> CH_PORT=9000 bulk-processor
```

## Installation

### From COPR (Recommended)

```bash
sudo dnf copr enable ki7mt/ionis-ai
sudo dnf install ionis-cuda
```

### Upgrading from ki7mt-ai-lab-cuda

The `ionis-cuda` package includes `Obsoletes: ki7mt-ai-lab-cuda` for seamless upgrade:

```bash
sudo dnf copr enable ki7mt/ionis-ai
sudo dnf upgrade --refresh
```

### From Source

```bash
git clone https://github.com/IONIS-AI/ionis-cuda.git
cd ionis-cuda
make all
sudo make install
```

## Related Repositories

| Repository | Purpose |
|------------|---------|
| [ionis-core](https://github.com/IONIS-AI/ionis-core) | The data spec, schemas, silver build and checks |
| [ionis-apps](https://github.com/IONIS-AI/ionis-apps) | Go data ingesters (WSPR, solar, contest, RBN) |
| [ionis-training](https://github.com/IONIS-AI/ionis-training) | PyTorch model training |
| [ionis-validate](https://github.com/IONIS-AI/ionis-validate) | Model validation suite (PyPI) |
| [ionis-docs](https://github.com/IONIS-AI/ionis-docs) | Documentation site |

## License

GPL-3.0-or-later — See [COPYING](COPYING)

## Author

Greg Beam, KI7MT

## Links

- **COPR:** https://copr.fedorainfracloud.org/coprs/ki7mt/ionis-ai/
- **Issues:** https://github.com/IONIS-AI/ionis-cuda/issues
