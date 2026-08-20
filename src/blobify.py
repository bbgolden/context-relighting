from vendor.DanbooRegion.segment import segment
from pathlib import Path
import cv2
import sys

img_path = Path(sys.argv[1])
img_dir = img_path.parent

if __name__ == "__main__":
    image = cv2.imread(img_path)
    skeleton, region, flatten = segment(image)
    cv2.imwrite(img_dir / f"{img_path.stem}_skeleton.png", skeleton)
    cv2.imwrite(img_dir / f"{img_path.stem}_region.png", region)
    cv2.imwrite(img_dir / f"{img_path.stem}_flatten.png", flatten)