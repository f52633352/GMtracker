# GeoTransformer Native Extension Build Inspection

- Expected module: `geotransformer.ext`
- setup.py exists: `true`
- Uses `CUDAExtension`: `true`
- Uses `CppExtension`: `false`
- CPU sources present: `true`
- CUDA sources present: `false`
- Documented build command: `python setup.py build develop`
- `cl` available: `false`
- `gcc` available: `false`
- `g++` available: `false`

The cloned repo's `setup.py` declares `CUDAExtension`, so a no-patch CPU-only build is not assumed.
