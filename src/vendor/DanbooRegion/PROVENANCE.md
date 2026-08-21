# Provenance

## DanbooRegion (code/, models/)

- **Source repository:** https://github.com/lllyasviel/DanbooRegion
- **Commit hash vendored:** e97958534d880178e1e40279566ce590223a20bf
- **Date vendored:** 8/17/2026
- **Vendored by:** Taj Bhattacharjee

### What was copied
- `code/ai.py` 
    - MODIFIED to allow `ONNX` format inference sessions
    - MODIFIED to remove dead functions
- `code/model.py` 
    - MODIFIED to remove deprecated imports
- `code/segment.py`
    - MODIFIED to accomodate merging appropriate regions into blobs
- `code/tricks.py`
- `code/DanbooRegion2020UNet.net` 
    - MODIFIED to `ONNX` format
- `code/srcnn.net` 
    - MODIFIED to `ONNX` format

### License / usage restrictions
DanbooRegion's model and data are **not licensed for commercial use**.
Per the upstream README's FAQ: non-commercial use only; contact the
original authors for any commercial licensing inquiry. This restriction
applies to this vendored copy and to any model/weights derived from it
(including converted ONNX artifacts in models/).

### Why vendored rather than a git submodule / dependency
Only some modules from the upstream repo are required for this project.
The upstream repo itself is unmaintained, so it's more efficient to
simply extract what's needed.

### Reproducing / updating this vendor copy
1. Clone upstream at the commit above (or a newer one, if updating).
2. Convert `NET` weights to `ONNX` (see `src/models/README.md`).
3. Leave all weights (both converted and newly trained) in 
    `src/models/`.