"""Task 00234. Either text check can block a claim of reliable reconstruction."""
from printed_scores import passes


def test_readiness():
    def result(balanced, prose, extra):
        def row(n):
            return dict(total=dict(total=100, correct=n))
        return dict(balanced=row(balanced), prose=row(prose), codec_paper_false_marks=extra)

    assert passes(result(95, 95, 0))
    assert not passes(result(100, 94, 0))
    assert not passes(result(94, 100, 0))
    assert not passes(result(100, 100, 1))
