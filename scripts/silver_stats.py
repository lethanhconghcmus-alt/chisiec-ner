"""Thống kê nhãn bạc: đồng thuận DeepSeek/Qwen theo nhãn và theo sách; chia train/dev cho fine-tune.

Dùng: python3 scripts/silver_stats.py --vote silver_vote.jsonl --split-out silver_split.json
Chia theo SÁCH-không-lẫn: dev lấy 10% đoạn ngẫu nhiên (seed 42); train là phần còn lại.
"""
import argparse, collections, json, random

ap = argparse.ArgumentParser()
ap.add_argument("--vote", required=True); ap.add_argument("--split-out")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.vote, encoding="utf-8")]
print("đoạn:", len(rows), "| ký tự:", sum(len(r["text"]) for r in rows))
st = collections.defaultdict(collections.Counter)
for r in rows:
    for lab in ("ZP", "ZF", "ZB"):
        g = sum(1 for e in r["agreed"] if e[2] == lab)
        d = sum(1 for e in r["only_ds"] if e[2] == lab)
        q = sum(1 for e in r["only_qw"] if e[2] == lab)
        for k, v in (("agreed", g), ("only_ds", d), ("only_qw", q)):
            st[lab][k] += v; st[r["book"]][k] += v
print(f"{'':16s}{'agreed':>8s}{'chỉ DS':>8s}{'chỉ QW':>8s}{'đồng thuận/DS':>16s}{'đồng thuận/QW':>16s}")
for k, c in st.items():
    ds, qw = c["agreed"] + c["only_ds"], c["agreed"] + c["only_qw"]
    print(f"{k[:14]:16s}{c['agreed']:8d}{c['only_ds']:8d}{c['only_qw']:8d}{c['agreed'] / max(1, ds):15.0%}{c['agreed'] / max(1, qw):16.0%}")
empty = sum(1 for r in rows if not r["agreed"])
print(f"đoạn không có thực thể đồng thuận: {empty} ({empty / len(rows):.0%})")
if a.split_out:
    idx = list(range(len(rows))); random.Random(a.seed).shuffle(idx)
    nd = len(idx) // 10
    json.dump({"dev": sorted(idx[:nd]), "train": sorted(idx[nd:])}, open(a.split_out, "w"))
    print("chia: train", len(idx) - nd, "dev", nd, "->", a.split_out)
