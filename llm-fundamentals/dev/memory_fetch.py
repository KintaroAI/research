"""Fetch pinned Qwen data and verify the reader against a fixed manifest."""
from hashlib import sha256
from pathlib import Path
from subprocess import run
from sys import argv

REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
ROOT = f"https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/{REV}"
FILES = {
    "LICENSE": "ef52482bb785733093dc9a2e8edd8e764c77d12d8e9d8f10a80c9b547d32d0f9",
    "config.json": "eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b",
    "generation_config.json": "ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors.index.json": "bc8aaa0c87d4335177e01c765f1de0db81661c67c1a72fbfb0d521b09f5ddc56",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model-00001-of-00002.safetensors": "67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
    "model-00002-of-00002.safetensors": "a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d"
}


def digest(p):
    h = sha256()
    with Path(p).open("rb") as fd:
        for buf in iter(lambda: fd.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def check(path, fetch=False):
    path = Path(path)
    if fetch:
        path.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        p = path / name
        if fetch and not p.exists():
            tmp = p.with_suffix(p.suffix + ".download")
            run(["curl", "-fSL", "--retry", "3", f"{ROOT}/{name}", "-o", tmp], check=True)
            if digest(tmp) != expected:
                raise ValueError(f"download checksum failure on {name}")
            tmp.replace(p)
        if digest(p) != expected:
            raise ValueError(f"unexpected {p}")


if __name__ == "__main__":
    check(Path(argv[1]), True)
    print("Verified all ten files at", REV)
