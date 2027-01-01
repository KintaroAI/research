"""Pin the E5 model and tokenizer. Network access only on an explicit fetch."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

REV = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
URL = f"https://huggingface.co/intfloat/e5-base-v2/resolve/{REV}/"
FILES = {
    "config.json": "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78",
    "model.safetensors": "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path, fetch=False):
    if fetch:
        path.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        file = path/name
        if not file.exists() and fetch:
            tmp = file.with_suffix(file.suffix + ".partial")
            subprocess.run(["curl", "-fsSL", "--retry", "3", URL + name, "-o", str(tmp)], check=True)
            if digest(tmp) != expected:
                raise ValueError(f"download failed verification for {name}")
            tmp.rename(file)
        if digest(file) != expected:
            raise ValueError(f"E5 file mismatch {file}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), fetch=True)
