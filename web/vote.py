"""
vote.py — gộp kết quả NER của nhiều model bằng bỏ phiếu theo span.

Mỗi model góp một phiếu (có thể có trọng số) cho mỗi span (start, end) nó dự đoán. Span được
giữ nếu tổng phiếu >= min_votes; nhãn = nhãn được nhiều phiếu nhất trong các model chọn span đó
(hoà → model đứng trước trong danh sách). Span chồng lấn: giữ span nhiều phiếu hơn, rồi dài hơn.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence


def vote(span_lists: Sequence[List[Dict]], min_votes: float = 2,
         weights: Optional[Sequence[float]] = None) -> List[Dict]:
    """span_lists[m] = các span {start, end, label} của model m trên cùng một đoạn văn."""
    weights = weights or [1.0] * len(span_lists)
    score: Dict[tuple, float] = defaultdict(float)
    label_score: Dict[tuple, Dict[str, list]] = defaultdict(dict)
    for m, (spans, w) in enumerate(zip(span_lists, weights)):
        for s in {(e["start"], e["end"], e["label"]) for e in spans}:
            score[s[:2]] += w
            ls = label_score[s[:2]].setdefault(s[2], [0.0, -m])
            ls[0] += w
    kept = sorted((k for k, v in score.items() if v >= min_votes),
                  key=lambda k: (-score[k], -(k[1] - k[0]), k[0]))
    taken = [False] * (max((k[1] for k in kept), default=0))
    out = []
    for start, end in kept:
        if any(taken[start:end]):
            continue
        taken[start:end] = [True] * (end - start)
        label = max(label_score[(start, end)].items(), key=lambda kv: kv[1])[0]
        out.append({"label": label, "start": start, "end": end, "votes": score[(start, end)]})
    return sorted(out, key=lambda e: e["start"])
