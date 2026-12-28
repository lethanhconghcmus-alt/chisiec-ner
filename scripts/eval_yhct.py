"""Chấm NER YHCT (ZP/ZF/ZB) trên gold test5.txt qua web local (http://localhost:8000).

Gold: github.com/wanghaisheng/tcm-entity (test5.txt, chữ giản thể, BIO mức ký tự, chưa rõ giấy phép).
Ánh xạ nhãn (cố định, xem docs/yhct_schema.md):
  中药 -> ZP | 方剂 -> ZF | 病名 + 证候 -> ZB | 煎服法, 书名, 作者, 症候 -> BỎ
  Dự đoán rơi vào span bị bỏ cũng bị bỏ (không tính FP).
ZB báo theo 2 định nghĩa:
  ZB-rộng = mọi 病名 + 证候 ;  ZB-lõi = 病名 + 证候 dài <= 4 chữ (xấp xỉ "bệnh/chứng/triệu chứng rõ ràng", bỏ mệnh đề dài).
Hai kiểu chấm: strict (đúng biên + nhãn) và lỏng (chồng >= 1 chữ, cùng nhãn).
Dự đoán được lưu vào --cache, câu lỗi (402, 502...) để None và không bị tính, nên chạy lại chỉ gọi phần còn thiếu.
Dùng: python3 scripts/eval_yhct.py --n 150 --models tcmner-hw llm-yhct-deepseek-v4-flash
"""
import argparse, collections, json, os, random, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

GOLD_URL = "https://raw.githubusercontent.com/wanghaisheng/tcm-entity/main/test5.txt"
MAP = {"中药": "ZP", "方剂": "ZF", "病名": "ZB", "证候": "ZB"}
DROP = {"煎服法", "书名", "作者", "症候"}
CORE_MAX = 4


def load(path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(GOLD_URL, path)
    sents, cur = [], []
    for l in open(path, encoding="utf-8"):
        p = l.rstrip("\n").split(" ")
        if len(p) >= 2 and p[0]:
            cur.append((p[0], p[-1]))
        elif cur:
            sents.append(cur); cur = []
    return sents + ([cur] if cur else [])


def spans(tags):
    out, i = [], 0
    while i < len(tags):
        if tags[i][:2] in ("B-", "I-"):
            typ = tags[i][2:]; j = i + 1
            while j < len(tags) and tags[j] == "I-" + typ:
                j += 1
            out.append((i, j, typ)); i = j
        else:
            i += 1
    return out


def call(model, text, url):
    for _ in range(2):
        try:
            r = urllib.request.Request(url + "/api/analyze", json.dumps(
                {"text": text, "segmenter": "none", "models": [model]}).encode(), {"content-type": "application/json"})
            d = json.load(urllib.request.urlopen(r, timeout=300))
            # pipeline tách câu ở 。！？； nên kết quả là danh sách theo từng câu: cộng dồn offset về văn bản gốc
            out, off = [], 0
            for sent, ents in zip(d["sentences"], d["results"][model]):
                out += [[e["start"] + off, e["end"] + off, e["label"]] for e in ents]
                off += len(sent)
            if "".join(d["sentences"]) != text:
                return None
            return out
        except Exception:
            time.sleep(2)
    return None


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="test5.txt"); ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--cache", default="yhct_preds.json"); ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    sents = load(a.gold)
    pool = [s for s in sents if 10 <= len(s) <= 120]
    random.seed(a.seed)
    sample = random.sample(pool, min(a.n, len(pool)))
    texts = ["".join(c for c, _ in s) for s in sample]
    cache = json.load(open(a.cache)) if os.path.exists(a.cache) else {}
    for m in a.models:
        c = cache.setdefault(m, {})
        todo = [t for t in texts if c.get(t) is None]
        with ThreadPoolExecutor(4) as ex:
            for t, r in zip(todo, ex.map(lambda t: call(m, t, a.url), todo)):
                c[t] = r
        json.dump(cache, open(a.cache, "w"), ensure_ascii=False)
    common = [i for i, t in enumerate(texts) if all(cache[m].get(t) is not None for m in a.models)]
    print(f"câu mẫu {len(sample)}, câu mọi model đều có kết quả: {len(common)}")
    defs = {"ZP": lambda t, n: t == "ZP", "ZF": lambda t, n: t == "ZF",
            "ZB-rộng": lambda t, n: t == "ZB", "ZB-lõi": lambda t, n: t == "ZB" and n <= CORE_MAX}
    for m in a.models:
        st = collections.Counter()
        for i in common:
            tags = [x[1] for x in sample[i]]
            g_all = spans(tags)
            skip = [(s, e) for s, e, t in g_all if t in DROP]
            gold = [(s, e, MAP[t]) for s, e, t in g_all if t in MAP]
            pred = [tuple(p) for p in cache[m][texts[i]] if not any(ov(p, q) for q in skip)]
            for name, f in defs.items():
                gt = "ZB" if name.startswith("ZB") else name
                G = [g for g in gold if g[2] == gt and f(g[2], g[1] - g[0])]
                # dự đoán ZB-lõi: chỉ tính dự đoán dài <= 4 để so cùng định nghĩa
                P = [p for p in pred if p[2] == gt and (name != "ZB-lõi" or p[1] - p[0] <= CORE_MAX)]
                st[name + "_g"] += len(G); st[name + "_p"] += len(P)
                st[name + "_tp"] += len(set(G) & set(P))
                st[name + "_lg"] += sum(any(ov(g, p) for p in P) for g in G)
                st[name + "_lp"] += sum(any(ov(p, g) for g in G) for p in P)
        print(f"\n{m}")
        for name in defs:
            g, p, tp, lg, lp = (st[name + k] for k in ("_g", "_p", "_tp", "_lg", "_lp"))
            f = lambda x, y: 2 * x * y / (x + y) if x + y else 0
            P, R = tp / max(1, p), tp / max(1, g); LP, LR = lp / max(1, p), lg / max(1, g)
            print(f"  {name:8s} gold={g:4d} | strict P={P:.2f} R={R:.2f} F1={f(P, R):.2f} | lỏng P={LP:.2f} R={LR:.2f} F1={f(LP, LR):.2f}")


if __name__ == "__main__":
    main()
