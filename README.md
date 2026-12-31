# vector-console-145 — Alan Vo

Current version: `1.1.0`.

> Work in progress. This checkpoint may be incomplete or fail tests. See PLAN.md and STATUS.md before use.


LLM inference server with continuous batching & SSD caching for Apple Silicon
— managed from the macOS menu bar.

## Version
0.1.0

## Overview
vector-console-145 is an LLM inference server optimized for Apple Silicon Macs,
featuring:
- Continuous batching for improved throughput
- SSD prompt caching with configurable stride
- Memory guard dynamic ceiling with reclaimable memory awareness
- Menu bar integration (future)

## Features (Round 1)
- **fp-001**: FastAPI `/v1/models` endpoint — list available models
- **fp-002**: Memory Guard dynamic ceiling fix — issue #4213: no more false
  WARNINGs when reclaimable memory is available
- **fp-003**: SSD prompt caching with configurable stride — issue #2647: store
  boundary snapshots every Nth block, reducing SSD write volume by stride factor

## Quick Start
```bash
# Install dependencies
pip install fastapi uvicorn

# Run the server
uvicorn app.server:app --host 127.0.0.1 --port 8000

# Test the endpoint
curl http://127.0.0.1:8000/v1/models
```

## Contact
- **Website**: https://alanvo.net
- **X (Twitter)**: https://x.com/alanvoasi

## Implementation Rounds
This repository uses incremental development: one small feature or bug fix
per round. See `PLAN.md` and `feature-plan.json` for the roadmap and
current feature status.

## License
Apache-2.0 (see project context)

Maintainer: Alan Vo <alanvo@gmail.com>
