import h5py, json
from pathlib import Path

if(__name__ == "__main__"):
    current_dir = Path(__file__).resolve().parent
    keras_model_path = current_dir / ".." / "models" / "DanbooRegion2020UNet.net"

    with h5py.File(keras_model_path, "r") as f:
        config = json.loads(f.attrs['model_config'])
        print(json.dumps(config["config"]["layers"][0], indent=2))