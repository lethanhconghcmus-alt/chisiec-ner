"""
market.py — công cụ NER / POS công khai để so với model của lab, quy về nhãn PER/LOC/ORG/DTM/TITLE.

Model cần thư viện ngoài (stanza, gliner, hanlp) chỉ hiện khi đã cài trong môi trường đang chạy.
POS (Koichi, Stanza) không phải NER: thực thể lấy từ NameType của PROPN, chỉ ra PER / LOC.
"""
from __future__ import annotations

from importlib.util import find_spec
from typing import Callable, Dict, List, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MARKET_MODELS: Dict[str, Dict] = {
    "hanja-ner": {"name": "SikuRoBERTa Hanja NER", "kind": "hf", "max_len": 256,
                  "hf": "seyoungsong/SikuRoBERTa-NER-AJD-KLC", "subfolder": "hface_model",
                  "labels": {"ajd_person": "PER", "ajd_location": "LOC", "ajd_other": "NOUN", "klc_other": "NOUN"},
                  "desc": "NER Hán văn Triều Tiên (thực lục + văn tập); PER / LOC / tên riêng khác"},
    "koichi-upos": {"name": "RoBERTa UPOS (Koichi)", "kind": "upos", "max_len": 256,
                    "hf": "KoichiYasuoka/roberta-classical-chinese-base-upos",
                    "desc": "POS Hán cổ UD-Kyoto; PROPN → PER / LOC"},
    "ancient-upos": {"name": "BERT-ancient UPOS (Koichi)", "kind": "upos", "max_len": 256,
                     "hf": "KoichiYasuoka/bert-ancient-chinese-base-upos",
                     "desc": "POS Hán cổ UD-Kyoto, backbone bert-ancient-chinese; PROPN → PER / LOC"},
    "stanza-lzh": {"name": "Stanza lzh", "kind": "stanza", "max_len": 256, "needs": "stanza",
                   "desc": "Stanford Stanza, tách từ + POS UD-Kyoto; PROPN → PER / LOC"},
    "gliner-multi": {"name": "GLiNER multi v2.1", "kind": "gliner", "max_len": 200, "needs": "gliner",
                     "hf": "urchade/gliner_multi-v2.1", "desc": "NER zero-shot đa ngữ, ngưỡng mặc định 0.5"},
    "tcmner-hw": {"name": "TCMNER (Monor) · YHCT", "kind": "hf", "max_len": 256, "simplify": True, "domain": "yhct",
                  "hf": "Monor/hwtcmner",
                  "labels": {"方剂": "ZF", "本草": "ZP", "病名": "ZB", "证型": "ZB", "症状": "ZB"},
                  "desc": "RoBERTa NER y học cổ truyền (Haiwei AI Lab), 6 nhãn gộp về ZP/ZF/ZB; bỏ 来源; luôn đổi giản thể"},
    "cluener": {"name": "CLUENER (hiện đại)", "kind": "hf", "max_len": 256, "simplify": True,
                "hf": "uer/roberta-base-finetuned-cluener2020-chinese",
                "labels": {"name": "PER", "address": "LOC", "scene": "LOC", "organization": "ORG",
                           "government": "ORG", "company": "ORG", "position": "TITLE", "book": "BOOK"},
                "desc": "NER tiếng Trung hiện đại — mốc so sánh; luôn đổi giản thể"},
    "hanlp-msra": {"name": "HanLP MSRA (hiện đại)", "kind": "hanlp", "max_len": 128, "simplify": True,
                   "needs": "hanlp", "desc": "HanLP ELECTRA-small, NER tiếng Trung hiện đại — mốc so sánh; luôn đổi giản thể"},
}
NAME_TYPES = {"Sur": "PER", "Giv": "PER", "Prs": "PER", "Geo": "LOC", "Nat": "LOC"}
GLINER_LABELS = {"person": "PER", "location": "LOC", "organization": "ORG", "date": "DTM", "official title": "TITLE"}
HANLP_LABELS = {"PERSON": "PER", "NR": "PER", "LOCATION": "LOC", "NS": "LOC",
                "ORGANIZATION": "ORG", "NT": "ORG", "DATE": "DTM"}

TagFn = Callable[[List[str]], List[List[str]]]
Word = Tuple[int, int, str]  # start, end, NameType ("" nếu không phải tên riêng)


def available_market() -> List[str]:
    return [k for k, v in MARKET_MODELS.items() if "needs" not in v or find_spec(v["needs"])]


def _bio(n: int, spans) -> List[str]:
    labels = ["O"] * n
    for start, end, typ in spans:
        if labels[start:end] == ["O"] * (end - start):
            labels[start:end] = [f"B-{typ}"] + [f"I-{typ}"] * (end - start - 1)
    return labels


def _name_spans(words: List[Word]) -> List[Word]:
    """PROPN → span; họ (Sur) đứng sát tên (Giv) thì gộp thành một PER."""
    spans, prev = [], None
    for start, end, nt in words:
        if nt == "Giv" and prev == (start, "Sur"):
            spans[-1] = (spans[-1][0], end, "PER")
        elif nt in NAME_TYPES:
            spans.append((start, end, NAME_TYPES[nt]))
        prev = (end, nt)
    return spans


def _name_type(feats: str) -> str:
    return next((f[9:] for f in feats.split("|") if f.startswith("NameType=")), "")


def _hf_char_labels(cfg: Dict, device) -> TagFn:
    """Nhãn gốc của model cho từng chữ (sub-token đầu)."""
    kw = {"subfolder": cfg["subfolder"]} if "subfolder" in cfg else {}
    tok = AutoTokenizer.from_pretrained(cfg["hf"], **kw)
    if not tok.is_fast:
        raise RuntimeError(f"{cfg['hf']}: cần fast tokenizer")
    model = AutoModelForTokenClassification.from_pretrained(cfg["hf"], **kw).to(device).eval()
    id2label = model.config.id2label

    @torch.no_grad()
    def tag(texts: List[str]) -> List[List[str]]:
        enc = tok([list(t) for t in texts], is_split_into_words=True, padding=True,
                  truncation=True, max_length=cfg["max_len"], return_tensors="pt")
        pred = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).tolist()
        result = []
        for b, t in enumerate(texts):
            labels, seen = ["O"] * len(t), set()
            for i, w in enumerate(enc.word_ids(batch_index=b)):
                if w is not None and w not in seen:
                    seen.add(w)
                    labels[w] = id2label[pred[b][i]]
            result.append(labels)
        return result

    return tag


def _load_hf(cfg: Dict, device) -> TagFn:
    raw = _hf_char_labels(cfg, device)

    def conv(lab: str) -> str:
        prefix, _, typ = lab.partition("-")
        return f"{'I' if prefix == 'I' else 'B'}-{cfg['labels'][typ]}" if typ in cfg["labels"] else "O"

    return lambda texts: [[conv(lab) for lab in labs] for labs in raw(texts)]


def _load_upos(cfg: Dict, device) -> TagFn:
    raw = _hf_char_labels(cfg, device)

    def words(labs: List[str]) -> List[Word]:
        out = []
        for i, lab in enumerate(labs):
            body = lab[2:] if lab[:2] in ("B-", "I-") else lab
            nt = _name_type(body) if body.startswith("PROPN") else ""
            if lab.startswith("I-") and out and out[-1][2] == nt:
                out[-1] = (out[-1][0], i + 1, nt)
            else:
                out.append((i, i + 1, nt))
        return out

    return lambda texts: [_bio(len(t), _name_spans(words(labs))) for t, labs in zip(texts, raw(texts))]


def _load_stanza(cfg: Dict, device) -> TagFn:
    import stanza
    nlp = stanza.Pipeline("lzh", processors="tokenize,pos", use_gpu=False, verbose=False)

    def tag(texts: List[str]) -> List[List[str]]:
        result = []
        for t in texts:
            words = [(w.start_char, w.end_char, _name_type(w.feats or "") if w.upos == "PROPN" and w.text.isalnum() else "")
                     for s in nlp(t).sentences for w in s.words]
            result.append(_bio(len(t), _name_spans(words)))
        return result

    return tag


def _load_gliner(cfg: Dict, device) -> TagFn:
    from gliner import GLiNER
    model = GLiNER.from_pretrained(cfg["hf"]).eval()

    def tag(texts: List[str]) -> List[List[str]]:
        # GLiNER tách từ theo khoảng trắng nên chèn khoảng trắng giữa các chữ; offset chia 2
        result = []
        for t in texts:
            ents = model.predict_entities(" ".join(t), list(GLINER_LABELS))
            result.append(_bio(len(t), [(e["start"] // 2, (e["end"] + 1) // 2, GLINER_LABELS[e["label"]])
                                        for e in ents]))
        return result

    return tag


def _load_hanlp(cfg: Dict, device) -> TagFn:
    import hanlp
    model = hanlp.load(hanlp.pretrained.ner.MSRA_NER_ELECTRA_SMALL_ZH, devices=-1)

    def tag(texts: List[str]) -> List[List[str]]:
        return [_bio(len(t), [(s, e, HANLP_LABELS[lab]) for _, lab, s, e in ents if lab in HANLP_LABELS])
                for t, ents in zip(texts, model([list(t) for t in texts]))]

    return tag


def load_market(name: str, device) -> TagFn:
    cfg = MARKET_MODELS[name]
    return {"hf": _load_hf, "upos": _load_upos, "stanza": _load_stanza,
            "gliner": _load_gliner, "hanlp": _load_hanlp}[cfg["kind"]](cfg, device)
