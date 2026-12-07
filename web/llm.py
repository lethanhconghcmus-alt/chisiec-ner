"""
llm.py — NER bằng LLM gốc (không fine-tune) qua API theo chuẩn OpenAI chat/completions.

Dịch vụ: Google Gemini, Groq, HuggingFace Inference Providers. Mỗi dịch vụ cần một key —
biến môi trường (GEMINI_API_KEY / GROQ_API_KEY / HF_TOKEN) hoặc file trong
~/.config/chisiec-ner/ (gemini_key, groq_key); HF còn đọc token của `hf auth login`.
Web chỉ hiện model của dịch vụ đã có key.

Prompt = định nghĩa 5 nhãn + vài ví dụ mẫu lấy từ tập TRAIN DVSKTT (dataset_v1), trả lời
dạng {thực thể|NHÃN} giống dữ liệu SFT. Kết quả lưu ở web/.llm_cache.json để cùng một
đoạn không bị gọi (và tính hạn mức) lại.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import requests
from huggingface_hub import get_token

CACHE_PATH = Path(__file__).parent / ".llm_cache.json"
KEY_DIR = Path.home() / ".config" / "chisiec-ner"
LLM_WINDOW = 200    # số chữ mỗi lần gọi
MAX_RETRIES = 6     # thử lại khi bị giới hạn tần suất (HTTP 429) hoặc lỗi máy chủ
TYPES = ("PER", "LOC", "ORG", "DTM", "TITLE")

PROVIDERS = {
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
               "env": "GEMINI_API_KEY", "file": "gemini_key", "workers": 2},
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions",
             "env": "GROQ_API_KEY", "file": "groq_key", "workers": 2},
    "hf": {"url": "https://router.huggingface.co/v1/chat/completions",
           "env": "HF_TOKEN", "file": None, "workers": 4},
}

# extra: tham số riêng của từng model (tắt chế độ "suy nghĩ" để trả lời thẳng định dạng)
LLM_MODELS = {
    "llm-gemini-3.5-flash": {"name": "Gemini 3.5 Flash · few-shot", "provider": "gemini",
                             "model": "gemini-3.5-flash", "extra": {"reasoning_effort": "none"},
                             "desc": "Google Gemini 3.5 Flash, few-shot, gói miễn phí AI Studio"},
    "llm-groq-qwen3.8-27b": {"name": "Qwen3.8-27B (Groq) · few-shot", "provider": "groq",
                             "model": "qwen/qwen3.8-27b", "extra": {"reasoning_effort": "none"},
                             "desc": "Qwen3.8-27B trên Groq, few-shot, gói miễn phí"},
    # Tài khoản HF hiện hết credit Inference Providers → tắt; bỏ comment khi có credit.
    # "llm-hf-qwen3.6-27b": {"name": "Qwen3.6-27B (HF) · few-shot", "provider": "hf",
    #                        "model": "Qwen/Qwen3.6-27B",
    #                        "extra": {"chat_template_kwargs": {"enable_thinking": False}},
    #                        "desc": "Qwen3.6-27B gốc (cùng base với bản SFT LoRA), few-shot, HF Inference Providers"},
}


def provider_key(provider: str) -> Optional[str]:
    cfg = PROVIDERS[provider]
    key = os.getenv(cfg["env"])
    if not key and cfg["file"] and (KEY_DIR / cfg["file"]).exists():
        key = (KEY_DIR / cfg["file"]).read_text(encoding="utf-8").strip()
    if not key and provider == "hf":
        key = get_token()
    return key or None


def available_llms() -> List[str]:
    return [m for m, cfg in LLM_MODELS.items() if provider_key(cfg["provider"])]


SYSTEM_PROMPT = """你是越南汉文史书《大越史記全書》的命名实体标注专家。
请在原文中用 {实体|类型} 标出所有命名实体，类型只能是：
PER 人名（含字、号、庙号、谥号所指的人）；LOC 地名（国、路、府、州、县、山、河、城等地点）；
ORG 机构、官署、朝代、军队、国家作为政治实体（如 翰林院、明國、莫兵）；
DTM 时间（年号纪年、干支、季节月日，整段时间作为一个实体，如 冬十二月初八日）；
TITLE 官职、爵位、封号、称号（如 太師、禮部左侍郎、登郡公）。
要求：逐字照抄原文，不增删、不改字、不加标点、不解释；只在实体两侧加 { 和 |类型}。没有实体就原样输出。"""

FEW_SHOT = [
    ("夏六月初七日洪水决安華坊堤通西湖.以翰林院檢討阮荗為清華憲察使.",
     "{夏六月初七日|DTM}洪水决{安華坊|LOC}堤通{西湖|LOC}.以{翰林院|ORG}檢討{阮荗|PER}為{清華憲察使|TITLE}."),
    ("順安府與莫兵相持後又移屯僊遊山.十一月太師鄭檢分兵攻快州洪州等府.",
     "{順安府|LOC}與{莫兵|ORG}相持後又移屯{僊遊山|LOC}.{十一月|DTM}{太師|TITLE}{鄭檢|PER}分兵攻{快州|LOC}{洪州|LOC}等府."),
    ("冬十二月初八日以禮部左侍郎楊直原兼翰林院事.是歳前大旱後大水傘圓三島山崩.",
     "{冬十二月初八日|DTM}以{禮部左侍郎|TITLE}{楊直原|PER}兼{翰林院|ORG}事.是歳前大旱後大水{傘圓三島|LOC}山崩."),
    ("節制鄭松率文武就青威奉迎聖駕雅樂偕行赴京.四月十六日帝登正殿受百官朝賀.",
     "{節制|TITLE}{鄭松|PER}率文武就{青威|LOC}奉迎{聖駕|ORG}雅樂偕行赴京.{四月十六日|DTM}帝登正殿受百官朝賀."),
]

ENT_RE = re.compile(r"\{([^{}|]+)\|([A-Z]+)\}")
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class LLMError(RuntimeError):
    pass


class _Cache:
    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        try:
            self.data: Dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def get(self, key: str) -> Optional[str]:
        return self.data.get(key)

    def put(self, key: str, value: str) -> None:
        with self.lock:
            self.data[key] = value
            self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")


_cache = _Cache(CACHE_PATH)


def _call(model_id: str, text: str) -> str:
    cfg = LLM_MODELS[model_id]
    prov = PROVIDERS[cfg["provider"]]
    key = f"{cfg['provider']}/{cfg['model']}\t{text}"
    cached = _cache.get(key)
    if cached is not None:
        return cached
    api_key = provider_key(cfg["provider"])
    if not api_key:
        raise LLMError(f"Chưa có key cho {cfg['provider']} (biến {prov['env']} hoặc ~/.config/chisiec-ner/)")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for src, tgt in FEW_SHOT:
        messages += [{"role": "user", "content": src}, {"role": "assistant", "content": tgt}]
    messages.append({"role": "user", "content": text})
    body = {"model": cfg["model"], "messages": messages, "temperature": 0,
            "max_tokens": 3 * len(text) + 200, **cfg.get("extra", {})}

    for attempt in range(MAX_RETRIES):
        r = requests.post(prov["url"], headers={"Authorization": f"Bearer {api_key}"},
                          json=body, timeout=180)
        if r.status_code == 200:
            break
        if r.status_code in (429, 500, 502, 503) and attempt < MAX_RETRIES - 1:
            wait = float(r.headers.get("retry-after") or 0) or min(60, 5 * 2 ** attempt)
            time.sleep(wait)
            continue
        detail = r.text[:300]
        if r.status_code == 402:
            detail = "tài khoản hết credit"
        elif r.status_code == 429:
            detail = "vượt hạn mức miễn phí (thử lại sau)"
        raise LLMError(f"{cfg['model']}: HTTP {r.status_code} — {detail}")
    out = r.json()["choices"][0]["message"].get("content") or ""
    out = THINK_RE.sub("", out).strip()
    _cache.put(key, out)
    return out


def align(text: str, output: str) -> List[str]:
    """{thực thể|NHÃN} trong câu trả lời → nhãn BIO trên `text`.

    LLM có thể chép sai vài chữ, nên mỗi thực thể được tìm lại trong `text` theo thứ tự,
    bắt đầu từ sau thực thể trước; thực thể không tìm thấy thì bỏ qua."""
    labels, pos = ["O"] * len(text), 0
    for m in ENT_RE.finditer(output):
        surface, typ = m.group(1), m.group(2)
        if typ not in TYPES:
            continue
        i = text.find(surface, pos)
        if i < 0:
            continue
        labels[i] = f"B-{typ}"
        for j in range(i + 1, i + len(surface)):
            labels[j] = f"I-{typ}"
        pos = i + len(surface)
    return labels


def make_tag_fn(model_id: str):
    workers = PROVIDERS[LLM_MODELS[model_id]["provider"]]["workers"]

    def tag(texts: List[str]) -> List[List[str]]:
        with ThreadPoolExecutor(workers) as ex:
            outputs = list(ex.map(lambda t: _call(model_id, t), texts))
        return [align(t, o) for t, o in zip(texts, outputs)]

    return tag
