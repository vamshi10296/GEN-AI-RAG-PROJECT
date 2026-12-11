"""Download the GGUF into .models and check its published SHA-256."""
import hashlib
from pathlib import Path
import subprocess
from generation import MODEL_FILE

DIGEST = "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370"
URL = "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/" + MODEL_FILE


def valid(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == DIGEST


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent / ".models" / MODEL_FILE
    dest.parent.mkdir(exist_ok=True)
    if not valid(dest):
        part = dest.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(part), URL], check=True)
        if not valid(part):
            part.unlink()
            raise SystemExit("Checksum failed. Run the download again.")
        part.replace(dest)
    print("Verified model:", dest.name)
