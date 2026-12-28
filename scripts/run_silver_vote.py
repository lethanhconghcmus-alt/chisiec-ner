"""Gán nhãn bạc YHCT: DeepSeek và Qwen (qua web local), giữ thực thể hai model cùng gán (đúng biên và nhãn).

Chạy lại được: kết quả từng (model, đoạn) ghi vào --raw (jsonl), đoạn đã có thì bỏ qua.
Ra: --out (jsonl): text, book, agreed (giao), only_ds, only_qw.
"""
import argparse, json, os, random, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

MODELS = {"ds": "llm-yhct-deepseek-v4-flash", "qw": "llm-yhct-qwen3.6-27b"}


def call(model, text, url):
    for k in range(3):
        try:
            r = urllib.request.Request(url + "/api/analyze", json.dumps(
                {"text": text, "segmenter": "none", "models": [model]}).encode(), {"content-type": "application/json"})
            d = json.load(urllib.request.urlopen(r, timeout=120))
            # pipeline tách câu ở 。！？； nên kết quả là danh sách theo từng câu: cộng dồn offset về đoạn gốc
            out, off = [], 0
            for sent, ents in zip(d["sentences"], d["results"][model]):
                out += [[e["start"] + off, e["end"] + off, e["label"]] for e in ents]
                off += len(sent)
            if "".join(d["sentences"]) != text:
                return None
            return out
        except Exception:
            time.sleep(2 * (k + 1))
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8")]
    by = {}
    for r in pool:
        by.setdefault(r["book"], []).append(r)
    rng = random.Random(a.seed)
    per = a.n // len(by)
    sample = []
    for b, rs in sorted(by.items()):
        rng.shuffle(rs); sample += rs[:per]
    for b, rs in sorted(by.items()):                      # bù phần dư nếu sách nào thiếu
        extra = [r for r in rs[per:] if r not in sample]
        sample += extra[: max(0, a.n - len(sample))]
    sample = sample[: a.n]
    raw = {}
    if os.path.exists(a.raw):
        for l in open(a.raw, encoding="utf-8"):
            x = json.loads(l); raw[(x["m"], x["text"])] = x["ents"]
    jobs = [(m, r["text"]) for r in sample for m in MODELS if raw.get((m, r["text"])) is None]
    print(f"mẫu {len(sample)} đoạn, cần gọi {len(jobs)} lệnh", flush=True)
    from concurrent.futures import as_completed
    with open(a.raw, "a", encoding="utf-8") as f, ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(call, MODELS[m], t, a.url): (m, t) for m, t in jobs}
        for i, fu in enumerate(as_completed(futs)):
            m, t = futs[fu]
            ents = fu.result()
            if ents is not None:
                raw[(m, t)] = ents
                f.write(json.dumps({"m": m, "text": t, "ents": ents}, ensure_ascii=False) + "\n"); f.flush()
            if i % 100 == 0:
                print("tiến độ", i, "/", len(jobs), flush=True)
    miss = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for r in sample:
            d, q = raw.get(("ds", r["text"])), raw.get(("qw", r["text"]))
            if d is None or q is None:
                miss += 1; continue
            A, B = {tuple(e) for e in d}, {tuple(e) for e in q}
            f.write(json.dumps({"book": r["book"], "text": r["text"], "agreed": sorted(A & B),
                                "only_ds": sorted(A - B), "only_qw": sorted(B - A)}, ensure_ascii=False) + "\n")
    print("xong; đoạn thiếu kết quả:", miss, "->", a.out)
