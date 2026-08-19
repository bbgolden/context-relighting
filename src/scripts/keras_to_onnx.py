import h5py, json
import numpy as np
import tensorflow as tf
import tf2onnx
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
spec = (tf.TensorSpec((None, 512, 512, 3), tf.float32, name="input_1"),)

if __name__ == "__main__":
    # sanity check before spending time on ONNX conversion
    dummy = np.random.rand(1, 512, 512, 3).astype("float32")
    out = model.predict(dummy)
    print(out.shape)

    model_proto, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=spec,
        opset=13,
        output_path=str(models_dir / "DanbooRegion2020.onnx"))