"""Freeze F314 Eight and write independent 16-ID records for F591."""
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from audit257 import digest
from subword_codec import restore
from subword_open import receive, send
from subword_tree import Tree


# F257 setup.json artifacts and F314 verified.json updates.Eight.weights.
HASHES = {
    'tokenizer.json': '6805faed79edd0cbdc8d35b23443c6522f6e1ae85cd9176535e65c8eec00c097',
    'Eight.pt': '419bf5148638b8d71208ffd2582d3e2e6447371bc0dad2639003413c3a1a1206',
}
CHUNK = 1024


class Eight:
    """Only a single event enters a record. The archived readout is for checks."""

    def __init__(self, data: Path, device: str, natural=True):
        data = Path(data).expanduser()
        vocab = data / 'exp_00257/001_corpus/tokenizer.json'
        weights = data / 'exp_00314/001_dose/Eight.pt'
        self.hashes = {p.name: digest(p) for p in (vocab, weights)}
        if self.hashes != HASHES:
            raise ValueError(f'Unexpected F257 or F314 artifact {self.hashes}')
        self.tokenizer = Tokenizer.from_file(str(vocab))
        self.fill = self.tokenizer.encode(' It was fun.', add_special_tokens=False).ids if natural else [13]
        if self.tokenizer.encode('.', add_special_tokens=False).ids != [13]:
            raise ValueError('Unexpected period ID')
        # Building the frozen writer must not change the adapter initialization.
        with torch.random.fork_rng(devices=[]):
            model = Tree('Mean')
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.model = model.eval().requires_grad_(False).to(device)
        self.device = next(model.parameters()).device

    def _rows(self, texts):
        pieces = self.tokenizer.encode_batch_fast(texts, add_special_tokens=False)
        rows = np.full((len(texts), 16), 13, dtype=np.int64)
        lengths = np.array([len(p.ids) for p in pieces])
        if lengths.min() < 1 or lengths.max() > 16:
            raise ValueError('Each record must contain 1 to 16 F257 IDs')
        for row, p in zip(rows, pieces):
            row[:len(p.ids)] = p.ids
            row[len(p.ids):] = (self.fill * 16)[:16-len(p.ids)]
        return rows, lengths

    @torch.no_grad()
    def encode(self, texts: list[str], check=True) -> tuple[torch.Tensor, list[bool]]:
        messages = torch.empty((len(texts), 2, 256), dtype=torch.float32, device='cpu')
        passed = []
        # send and receive use the original CUDA BF16 computation and fixed
        # minibatches, independent of the length of the final event list.
        with torch.cuda.device(self.device):
            for start in range(0, len(texts), CHUNK):
                rows, lengths = self._rows(texts[start:start + CHUNK])
                wire, _ = send(self.model, rows, 16)
                messages[start:start + len(rows)] = restore(wire, 'cpu')
                if check:
                    _, ids = receive(self.model, wire, 16, 1)
                    pad = np.arange(16) >= lengths[:, None]
                    passed.extend(((ids == rows) | pad).all(1).tolist())
        return messages, passed


def qualify(data):
    """Separate small primer. Count every unique event exactly once per role."""
    import memory_boxes as boxes
    natural = Eight(data, 'cuda')
    period = Eight(data, 'cuda', natural=False)
    for w in boxes.WORDINGS:
        for key in ('left', 'right'):
            examples = sorted({r[key] for r in boxes.rows('pilot', w)})
            for name, writer in (('period', period), ('natural', natural)):
                _, ok = writer.encode(examples)
                print(w, key, name, sum(ok), len(ok), [t for t, valid in zip(examples,ok) if not valid][:2])


if __name__ == '__main__':
    import sys
    qualify(sys.argv[1])
