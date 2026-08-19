import numpy as np
import h5py, json
import tensorflow as tf
from pathlib import Path

current_dir = Path(__file__).resolve().parent
models_dir = current_dir / ".." / "code"
weights_path = models_dir / "DanbooRegion2020UNet.net"

with h5py.File(weights_path, "r") as f:
    config = json.loads(f.attrs["model_config"])

model = tf.keras.models.model_from_json(
    json.dumps(config),
    custom_objects={"Model": tf.keras.Model})
model.load_weights(str(weights_path))

dummy = np.random.rand(1, 512, 512, 3).astype(np.float32)
np.save("test_input.npy", dummy)
np.save("keras_output.npy", model.predict(dummy))