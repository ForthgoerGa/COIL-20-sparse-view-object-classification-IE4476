"""Download and extract the processed COIL-20 dataset (1440 PNG images) into ./data."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/"
       "coil-20/coil-20-proc.zip")

if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)
    print("downloading", URL)
    blob = urllib.request.urlopen(URL, timeout=180).read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".png") and ".." not in n]
        zf.extractall(out, members=names)
    print(f"extracted {len(names)} images to {out / 'coil-20-proc'}")
