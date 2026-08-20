"""
Create a random input and sample results from the original Keras model
to use as accuracy testing fixtures. This MUST be run in the pinned legacy 
environment at Python 3.6.

PARAMETERS
----------
keras_weights_path: The file (.net) that contains Keras model weights.
fixtures_target_dir: The directory in which to generate the fixtures.
"""

import numpy as np
import h5py, json
import tensorflow as tf
import sys
from pathlib import Path

keras_weights_path = Path(sys.argv[1])
fixtures_target_dir = Path(sys.argv[2])

with h5py.File(keras_weights_path, "r") as f:
    config = json.loads(f.attrs["model_config"])

model = tf.keras.models.model_from_json(
    json.dumps(config),
    custom_objects={"Model": tf.keras.Model})
model.load_weights(str(keras_weights_path))

dummy = np.random.rand(1, 512, 512, 3).astype(np.float32)
np.save(fixtures_target_dir / "test_input.npy", dummy)
np.save(fixtures_target_dir / "keras_output.npy", model.predict(dummy))