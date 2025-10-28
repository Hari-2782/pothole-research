import os
from PIL import Image

root = r"D:\download\research\pothole_dataset_v8"
err = False
for split in ("train", "valid"):
    labdir = os.path.join(root, split, "labels")
    imdir = os.path.join(root, split, "images")
    if not os.path.isdir(labdir):
        continue
    for f in os.listdir(labdir):
        if not f.endswith(".txt"):
            continue
        labpath = os.path.join(labdir, f)
        imgpath = os.path.join(imdir, f.replace(".txt", ".jpg"))
        if not os.path.exists(imgpath):
            print("Missing image for", f)
            err = True
            continue
        w, h = Image.open(imgpath).size
        with open(labpath) as fh:
            for i, line in enumerate(fh, 1):
                parts = line.split()
                if len(parts) < 5:
                    print(f"{labpath}:{i} invalid label -> {line.strip()}")
                    err = True
                    continue
                try:
                    _, cx, cy, wr, hr = map(float, parts[:5])
                except:
                    print(f"{labpath}:{i} parse error -> {line.strip()}")
                    err = True
                    continue
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 <= wr <= 1.0 and 0.0 <= hr <= 1.0):
                    print(f"{labpath}:{i} out of range -> {cx, cy, wr, hr}")
                    err = True

if err:
    print("Label issues detected")
    exit(1)
else:
    print("Labels look OK")
