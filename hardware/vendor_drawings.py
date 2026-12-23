"""Optional. Download both complete, unmodified Sipeed drawings for offline use."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "vendor"
BASE = "https://dl.sipeed.com/TANG/Nano%209K/2_Schematic/"
FILES = {
    "Tang_Nano_9k_3672_Schematic.pdf": "71ccf1b7731589c8bc5b4c1dcf0c8906f52831785c703732d43a70f01ec574ec",
    "Tang_nano_9K_3674_schematics.pdf": "5e720b0d128dab277896290ca41bb290c5a533adf04b4c4baa4546844be8f3d8",
}

if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = ROOT / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=45) as response:
                data = response.read()
        if not data.startswith(b"%PDF-") or hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(
                f"{name} differs from the reviewed drawing. Check the revision at {BASE}"
            )
        if not path.exists():
            path.write_bytes(data)
        print(f"Verified {path.name}")
