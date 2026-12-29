"""Fail closed on missing measurements, inadequate samples or failed controls."""
from dataclasses import asdict, dataclass
import math
import operator

OPS = {">=": operator.ge, "<=": operator.le, "<": operator.lt, ">": operator.gt,
       "==": operator.eq}


@dataclass(frozen=True)
class Requirement:
    metric: str
    group: str
    op: str
    limit: float
    min_count: int
    reason: str


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def assess(claim, requirements, observations):
    """Each observation is (value, count), keyed by (metric, group)."""
    if not claim.strip() or not requirements:
        raise ValueError("a claim and at least one prerequisite are required")
    checks = []
    keys = set()
    for rule in requirements:
        key = rule.metric, rule.group
        if (not all(key) or not rule.reason or key in keys or rule.op not in OPS
                or not finite(rule.limit) or type(rule.min_count) is not int or rule.min_count < 1):
            raise ValueError(f"bad or duplicate prerequisite {rule}")
        keys.add(key)
        value, n = observations.get(key, (None, None))
        measured = finite(value) and type(n) is int and n >= 0
        ok = measured and n >= rule.min_count and OPS[rule.op](value, rule.limit)
        checks.append(dict(**asdict(rule), value=value if measured else None,
                           count=n if measured else None, passed=ok))
    return dict(claim=claim, passed=all(r['passed'] for r in checks), checks=checks)
