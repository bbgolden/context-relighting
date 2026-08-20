"""
Convert legacy Keras model weights to the modern ONNX standard. This
MUST be run in the pinned legacy environment at Python 3.6.

PARAMETERS
----------
keras_weights_path: The file (.net) that contains Keras model weights.
onnx_target_dir: The directory in which to generate the converted ONNX 
    weights.
"""

import h5py, json
import tensorflow as tf
import tf2onnx
import sys
from pathlib import Path

keras_weights_path = Path(sys.argv[1])
onnx_target_dir = Path(sys.argv[2])

if __name__ == "__main__":
    with h5py.File(keras_weights_path, "r") as f:
        config = json.loads(f.attrs["model_config"])

    model = tf.keras.models.model_from_json(
        json.dumps(config),
        custom_objects={"Model": tf.keras.Model})
    model.load_weights(str(keras_weights_path))

    # reconstruct model's with dynamic input/output shapes
    # this is necessary because of old forced graph from Keras training
    dynamic_input = tf.keras.Input(shape=(None, None, 3), name="model_in")
    dynamic_output = model(dynamic_input)
    dynamic_model = tf.keras.Model(inputs=dynamic_input, outputs=dynamic_output)

    model_proto, _ = tf2onnx.convert.from_keras(
        dynamic_model,
        opset=13,
        output_path=onnx_target_dir / f"{keras_weights_path.stem}.onnx")