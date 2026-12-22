import pytest

import rates


@pytest.mark.parametrize("name,rate",[("Ten",.0003),("Triple",.00009)])
def test_same_mask_and_rate(monkeypatch,name,rate):
    monkeypatch.setattr(rates.torch.cuda,"Stream",lambda: None)
    seen = []

    def test_parity(vision,discs,arms,lr):
        seen.append((vision,discs,arms,lr))

    def train(out,arm,vision,discs,mask,lr):
        assert out=="output" and arm==name
        seen.append((vision,discs,(mask,),lr))

    monkeypatch.setattr(rates.vectors_check,"parity",test_parity)
    monkeypatch.setattr(rates.vectors_train,"train",train)
    for action in ("parity","train"):
        rates.run(action,name,"output","vision","discs")
    assert seen==[("vision","discs",("Vectors",),rate)]*2
