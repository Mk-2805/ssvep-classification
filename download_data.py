"""Download subjects S001-S010 of the wearable SSVEP dataset (Zhu et al., 2021) into data/raw/."""
import urllib.request
import zipfile
from pathlib import Path

BASE = "http://bci.med.tsinghua.edu.cn/upload/zhufangkun/"
FILES = ["Readme.pdf", "stimulation_information.pdf", "S001-S010.zip"]
RAW = Path(__file__).parent / "data" / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW / name
        if not target.exists():
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(BASE + name, target)
    with zipfile.ZipFile(RAW / "S001-S010.zip") as z:
        z.extractall(RAW)
    print("Done:", sorted(p.name for p in RAW.glob("S0*.mat")))


if __name__ == "__main__":
    main()
