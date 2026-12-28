"""Tạo kho đoạn cho nhãn bạc YHCT từ các sách y án KHÔNG nằm trong gold (train5/dev5/test5).

Bước: bỏ dòng metadata, nối dòng, cắt đoạn 20-120 ký tự ở dấu câu, bỏ mọi đoạn có 10-gram chữ Hán trùng gold,
rồi lấy mẫu đều theo sách (seed cố định). Nguồn sách: repo wanghaisheng/tcm-entity (GBK, giản thể).
Dùng: python3 scripts/build_silver_pool.py --repo DIR --books 399-张聿青医案 396-孙文垣医案 378-王氏医案绎注 --out pool.jsonl
"""
import argparse, json, random, re

HAN = re.compile(r"[^一-鿿]")
META = re.compile(r"^(<|书名：|作者：|朝代：|年份：|属性：?$)")
N = 10


def gold_shingles(repo):
    sh = set()
    for f in ("train5", "dev5", "test5"):
        cur = []
        for l in open(f"{repo}/{f}.txt", encoding="utf-8"):
            p = l.rstrip("\n").split(" ")
            if len(p) >= 2 and p[0]:
                cur.append(p[0])
            elif cur:
                t = HAN.sub("", "".join(cur)); sh |= {t[i:i + N] for i in range(len(t) - N + 1)}; cur = []
        if cur:
            t = HAN.sub("", "".join(cur)); sh |= {t[i:i + N] for i in range(len(t) - N + 1)}
    return sh


def chunks(path, lo=20, hi=120):
    out = []
    for blk in re.split(r"\n\s*\n", open(path, encoding="gb18030", errors="ignore").read()):
        lines = [l.strip() for l in blk.split("\n") if l.strip() and not META.match(l.strip())]
        t = re.sub(r"^属性：", "", "".join(lines))
        t = re.sub(r"\s+", "", t)
        for sent in re.findall(r"[^。！？；]+[。！？；]?", t):
            out.append(sent)
    res, buf = [], ""
    for s in out:
        if len(buf) + len(s) > hi and len(buf) >= lo:
            res.append(buf); buf = ""
        buf += s
        if len(buf) >= 60:
            res.append(buf); buf = ""
    if len(buf) >= lo:
        res.append(buf)
    return [c for c in res if lo <= len(c) <= hi + 40 and len(HAN.sub("", c)) >= 15]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--books", nargs="+", required=True)
    ap.add_argument("--n-per-book", type=int, default=0, help="0 = giữ hết kho, ghi ra pool.jsonl")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = gold_shingles(a.repo)
    rows, stat = [], {}
    for b in a.books:
        cs = chunks(f"{a.repo}/{b}.txt")
        keep = []
        for c in cs:
            t = HAN.sub("", c)
            if any(t[i:i + N] in g for i in range(len(t) - N + 1)):
                continue
            keep.append(c)
        stat[b] = (len(cs), len(keep), sum(map(len, keep)))
        random.Random(a.seed).shuffle(keep)
        if a.n_per_book:
            keep = keep[:a.n_per_book]
        rows += [{"book": b, "text": c} for c in keep]
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for b, (n, k, ch) in stat.items():
        print(f"{b}: {n} đoạn, giữ {k} (bỏ {n - k} do trùng gold), {ch} ký tự")
    print("ghi", len(rows), "đoạn ->", a.out)
