# GeoTransformer Environment Plan

- Recommended by GeoTransformer README: Python 3.8, PyTorch 1.7.1, CUDA 11.x, Open3D 0.11.2.
- Current stage avoids system-level packages and CUDA compilation.
- Prefer isolated conda env `geotransformer_py38` if conda is available.
- Smoke remains blocked if the isolated env cannot import Open3D/GeoTransformer dependencies.
