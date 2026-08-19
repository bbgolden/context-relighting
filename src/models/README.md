## The `src/models/` directory
This directory exists to hold model weights, which are not currently tracked in 
version control. To obtain the standard blobifying model weights, see steps
below. The original weights are from `DanbooRegion/code/DanbooRegion2020UNet.net`.

## Reconstructing `ONNX` files from `NET` files
1. In a separate environment pinned at Python 3.6, install `tensorflow==1.15.5` 
    and `tf2onnx`.
2. Using the `NET` file to be converted, run the `keras_to_onnx.py` script from 
    `src/scripts/`. You will need to adjust the file paths appropriately.
3. Run `gen_keras_bench.py` from `src/scripts` in the pinned environment to obtain 
    result samples from the `NET` weights.
4. Run `test_onnx_conversion.py` from `src/tests` to determine the conversion accuracy.

This process is necessary because the modern version of the `marshal` package is
not capable of executing lambdas from older versions of Python.