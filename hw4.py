"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

import math
from bs4 import BeautifulSoup, NavigableString, Tag
from rank_bm25 import BM25Okapi

LEGAL_SUFFIX_RE = re.compile(r"[,\s]+(Inc|Corp|Corporation|Ltd|Limited|plc|PLC|LLC|Co|Group|Holdings|SA|AG|NV)\.?$")
CHUNK_TARGET = 1200          # soft target for prose chunks
KNOWN_COMPANIES: dict[str, str] = {}   # company_key -> display name, filled by chunk_document
KNOWN_BROKERS: set[str] = set()        # lower-case broker / audit firm names seen in the corpus

STOPWORDS = set("""a an the of in on at to for from by with and or but is are was were be been did does do had has have
what which who whom whose how much many when where why that this these those its it their there than as into per
company companies usd million millions percent value end year fiscal fy amount total held hold report reported
generate generated earn earned give gives set sets announce announced spend spent during according s
city firm firms management guide guided growth forecast forecasts quarter fourth third second first investment statement
statements officer name named person people largest highest lowest higher lower more less most least""".split())

SYNONYMS = {
    "employees": ["employees", "headcount", "people"],
    "headcount": ["employees", "headcount"],
    "cash": ["cash", "equivalents"],
    "borrowing": ["borrowings", "long-term", "debt"],
    "debt": ["borrowings", "debt"],
    "auditor": ["audited", "auditor", "independent"],
    "audit": ["audited", "auditor", "independent"],
    "headquartered": ["headquarters"],
    "ceo": ["chief", "executive", "officer"],
    "cfo": ["chief", "financial", "officer"],
    "repurchase": ["repurchase", "buyback", "programme"],
    "guide": ["guidance", "guided", "outlook"],
    "forecast": ["estimate", "estimates", "fy2026e"],
    "target": ["target", "price"],
    "rating": ["rating", "buy", "hold", "reduce"],
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _stem(tok: str) -> str:
    tok = tok.lower().strip("'")
    if tok.endswith("'s"):
        tok = tok[:-2]
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > 4 + len(suf) - 1 and tok.endswith(suf) and not tok.isdigit():
            return tok[: -len(suf)]
    return tok


def _tokens(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())
    return [_stem(t) for t in raw]


def _strip_suffix(name: str) -> str:
    name = _clean(re.sub(r"\(.*?\)", "", name))
    prev = None
    while prev != name:
        prev, name = name, LEGAL_SUFFIX_RE.sub("", name).strip()
    return name


def _cell_text(cell) -> str:
    return _clean(cell.get_text(" "))


def table_to_text(table_html: str) -> str:
    """Task 1.1: one line per table row, each value with its row label and its column header."""
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return ""
    lines = []
    caption = table.find("caption")
    if caption:
        lines.append(_cell_text(caption))
    rows = table.find_all("tr")
    headers: list[str] = []
    thead = table.find("thead")
    body_rows = rows
    if thead is not None:
        hr = thead.find("tr")
        headers = [_cell_text(c) for c in hr.find_all(["th", "td"])] if hr else []
        body_rows = [r for r in rows if r.find_parent("thead") is None]
    elif rows and all(c.name == "th" for c in rows[0].find_all(["th", "td"])):
        headers = [_cell_text(c) for c in rows[0].find_all(["th", "td"])]
        body_rows = rows[1:]
    for tr in body_rows:
        cells = [_cell_text(c) for c in tr.find_all(["th", "td"])]
        if not cells:
            continue
        if len(cells) == 1:
            lines.append(cells[0])          # section row such as "Current assets"
            continue
        label, values = cells[0], cells[1:]
        parts = [label]
        for i, v in enumerate(values, 1):
            h = headers[i] if i < len(headers) and headers[i] else f"col{i}"
            parts.append(f"{h}: {v}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _doc_metadata(soup) -> dict:
    h1 = soup.find("h1")
    h1_text = _cell_text(h1) if h1 else ""
    full = _clean(soup.get_text(" "))
    broker = soup.find(class_="broker")
    head = full[:1500]
    if broker is not None or re.search(r"results review", head, re.I):
        doc_type = "research_report"
        m = re.search(r"FY\s?(\d{4})\s+results review", head, re.I)
        if broker is not None:
            KNOWN_BROKERS.add(_clean(broker.get_text(" ").split("|")[0]).lower())
    elif re.search(r"earnings (conference )?call", head, re.I):
        doc_type = "earnings_call"
        m = re.search(r"Full Year (\d{4})", head, re.I) or re.search(r"FY\s?(\d{4})", head)
    else:
        doc_type = "annual_report"
        m = re.search(r"Annual Report (\d{4})", head, re.I) or re.search(r"fiscal year ended[^0-9]*\d{1,2} \w+ (\d{4})", head, re.I)
    if m is None:
        m = re.search(r"(20\d{2})", head)
    year = int(m.group(1)) if m else None
    company = _strip_suffix(h1_text.split("|")[0])
    return {"company": company, "fiscal_year": year, "doc_type": doc_type}


def _blocks(node, section: list[str], out: list):
    """Walk the HTML in order: ('text', section, text) and ('table', section, text) blocks."""
    for el in node.children:
        if isinstance(el, NavigableString):
            t = _clean(str(el))
            if t:
                out.append(("text", " > ".join(section), t))
            continue
        if not isinstance(el, Tag) or el.name in ("nav", "script", "style", "head", "title"):
            continue
        if el.name in ("h1", "h2"):
            section[:] = [_cell_text(el)]
            out.append(("text", " > ".join(section), _cell_text(el)))
        elif el.name in ("h3", "h4"):
            section[:] = section[:1] + [_cell_text(el)]
            out.append(("text", " > ".join(section), _cell_text(el)))
        elif el.name == "table":
            out.append(("table", " > ".join(section), table_to_text(str(el))))
        elif el.name in ("ul", "ol"):
            for li in el.find_all("li", recursive=False):
                out.append(("text", " > ".join(section), "- " + _cell_text(li)))
        elif el.name in ("p", "li", "b", "small", "span", "a", "strong"):
            t = _cell_text(el)
            if t:
                out.append(("text", " > ".join(section), t))
        else:
            _blocks(el, section, out)


def _split_long(text: str, limit: int) -> list[str]:
    pieces, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        while len(sent) > limit:
            pieces.append(sent[:limit]); sent = sent[limit:]
        if cur and len(cur) + 1 + len(sent) > limit:
            pieces.append(cur); cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: section-aware chunks; one chunk per table (split by rows if too long), with a header."""
    soup = BeautifulSoup(html, "lxml")
    meta = _doc_metadata(soup)
    if meta["company"]:
        KNOWN_COMPANIES[company_key(meta["company"])] = meta["company"]
    for li in soup.find_all("li"):              # analysts' firms on earnings calls are brokers
        t = _cell_text(li)
        if " - " in t and re.search(r"Securities|Research|Capital|Partners|Bank|Markets", t):
            KNOWN_BROKERS.add(t.split(" - ", 1)[1].strip().lower())
    m = re.search(r"([A-Z][\w&]+(?: [A-Z][\w&]+)* (?:LLP|LLC))\s+audited", soup.get_text(" "))
    if m:
        KNOWN_BROKERS.add(m.group(1).lower())
    body = soup.body or soup
    blocks: list = []
    _blocks(body, [], blocks)

    kind = meta["doc_type"].replace("_", " ")
    def header(section: str) -> str:
        h = f"{meta['company']} | {kind} FY{meta['fiscal_year']}"
        return (h + (f" | {section}" if section else ""))[:250] + "\n"

    docs: list[Document] = []
    def emit(section: str, body_text: str, extra: dict):
        docs.append(Document(page_content=header(section) + body_text,
                             metadata={"source": file_name, **meta, "section": section, **extra}))

    buf, buf_sec = [], None
    def flush():
        nonlocal buf, buf_sec
        if buf:
            emit(buf_sec or "", "\n".join(buf), {"kind": "text"})
        buf, buf_sec = [], None

    for typ, sec, text in blocks:
        limit = MAX_CHUNK_CHARS - len(header(sec)) - 5
        if typ == "table":
            flush()
            lines = text.split("\n")
            cap = lines[0] if lines else ""
            cur = [cap]
            for line in lines[1:]:
                if len("\n".join(cur + [line])) > limit:
                    emit(sec, "\n".join(cur), {"kind": "table"})
                    cur = [cap + " (continued)", line]
                else:
                    cur.append(line)
            emit(sec, "\n".join(cur), {"kind": "table"})
            continue
        top = sec.split(" > ")[0]
        if buf and (buf_sec or "").split(" > ")[0] != top:
            flush()
        for piece in _split_long(text, limit):
            if buf and len("\n".join(buf + [piece])) > min(CHUNK_TARGET, limit):
                flush()
            if not buf:
                buf_sec = sec
            buf.append(piece)
    flush()
    return docs


# ----------------------------------------------------------------------------- query parsing

def _find_companies(question: str) -> list[str]:
    q = question
    found: list[tuple[int, str]] = []
    taken = []
    for key, name in sorted(KNOWN_COMPANIES.items(), key=lambda kv: -len(kv[1])):
        for m in re.finditer(r"\b" + re.escape(name) + r"\b", q, re.I):
            # "Northgate Robotics" must not match "Northgate Robotic Systems": require no extra capitalised word after it
            after = q[m.end():]
            if re.match(r"\s+(?!or\b|and\b)[A-Z][a-z]", after) and not re.match(r"\s+(?:FY|Q\d)", after):
                continue
            if any(s <= m.start() < e for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), name))
    # Unknown companies: capitalised multi-word names that look like a company
    first_words = {k.split()[0] for k in KNOWN_COMPANIES}
    for m in re.finditer(r"\b([A-Z][a-zA-Z&]+(?:\s+[A-Z][a-zA-Z&]+){1,3})('s|'|\b)", q):
        name, poss = m.group(1), m.group(2)
        if any(s <= m.start(1) < e for s, e in taken):
            continue
        words = name.split()
        while words and words[0] in ("What", "Which", "Who", "How", "In", "On", "Did", "Does", "Was", "Were", "The"):
            words = words[1:]
        if len(words) < 2:
            continue
        name = " ".join(words)
        if name.lower() in KNOWN_BROKERS or any(b in name.lower() for b in KNOWN_BROKERS):
            continue
        if re.search(r"\b(Chief|Officer|December|January|Asia|Europe|America|Americas|Middle|Pacific|Africa|Securities|Research|Capital|LLP)\b", name):
            continue
        if poss in ("'s", "'") or words[0].lower() in first_words:
            taken.append((m.start(1), m.end(1)))
            found.append((m.start(1), name))
    found.sort()
    out = []
    for _, n in found:
        if company_key(n) not in {company_key(x) for x in out}:
            out.append(n)
    return out


def parse_query(question: str) -> dict:
    """Task 2.2: rules and regular expressions (no LLM)."""
    q = question
    m = re.search(r"\bFY\s?(\d{4})\b", q) or re.search(r"\b(19\d{2}|20\d{2})\b", q)
    year = int(m.group(1)) if m else None
    ql = q.lower()
    if re.search(r"earnings call|conference call|earnings conference", ql):
        doc_type = "earnings_call"
    elif re.search(r"\brating\b|target price|forecast|estimate|results review|broker|\bupgrade|\bdowngrade|price target", ql) \
            or any(b in ql for b in KNOWN_BROKERS if "llp" not in b):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"
    return {"companies": _find_companies(q), "fiscal_year": year, "doc_type": doc_type}


# ----------------------------------------------------------------------------- index and retrieval

def build_index(chunks: list[Document]) -> Any:
    toks = [_tokens(c.page_content) for c in chunks]
    bm25 = BM25Okapi(toks, k1=1.2, b=0.5)
    vocab = set()
    for t in toks:
        vocab.update(t)
    by_doc: dict[tuple, list[int]] = {}
    years: dict[str, set] = {}
    for i, c in enumerate(chunks):
        md = c.metadata
        key = company_key(md.get("company", ""))
        by_doc.setdefault((key, md.get("doc_type"), md.get("fiscal_year")), []).append(i)
        years.setdefault(md.get("doc_type"), set()).add(md.get("fiscal_year"))
    return {"chunks": chunks, "bm25": bm25, "by_doc": by_doc, "vocab": vocab,
            "stems5": {v[:5] for v in vocab}, "years": years}


def _query_tokens(question: str, companies: list[str]) -> list[str]:
    q = question
    for c in companies:
        q = re.sub(re.escape(c), " ", q, flags=re.I)
    raw = [t for t in re.findall(r"[a-z0-9]+", q.lower()) if t not in STOPWORDS]
    out = []
    for t in raw:
        out.append(t)
        out.extend(SYNONYMS.get(t, []))
    return [_stem(t) for t in out]


def _target_docs(index, ckey: str, year, doc_type) -> list[tuple]:
    have = {k for k in index["by_doc"] if k[0] == ckey}
    if not have:
        return []
    if doc_type != "annual_report":
        t = [k for k in have if k[1] == doc_type]
        if t:
            return sorted(t, key=lambda k: -(k[2] or 0))
    ann = sorted([k for k in have if k[1] == "annual_report"], key=lambda k: -(k[2] or 0))
    if year is not None:
        exact = [k for k in ann if k[2] == year]
        nxt = [k for k in ann if k[2] == year + 1]   # prior-year column of the next report
        if exact or nxt:
            return exact + nxt
    return ann or sorted(have)


def _ranked(index, keys: list[tuple], qtoks: list[str], weight_first: float = 1.0) -> list[tuple[float, int]]:
    scores = index["bm25"].get_scores(qtoks)
    res = []
    for rank, k in enumerate(keys):
        w = 1.0 if rank == 0 else 0.6
        for i in index["by_doc"][k]:
            res.append((scores[i] * w, i))
    res.sort(key=lambda x: -x[0])
    return res


def _missing_terms(index, question: str, companies: list[str]) -> list[str]:
    toks = _query_tokens(question, companies)
    raw = [t for t in re.findall(r"[a-z]+", re.sub("|".join(map(re.escape, companies)) or "^$", " ", question, flags=re.I).lower())
           if t not in STOPWORDS and len(t) >= 4]
    return [t for t in raw if _stem(t) not in index["vocab"] and _stem(t)[:5] not in index["stems5"]]


def retrieve(index: Any, question: str) -> list[Document]:
    parsed = parse_query(question)
    companies, year, doc_type = parsed["companies"], parsed["fiscal_year"], parsed["doc_type"]
    keys_known = {k[0] for k in index["by_doc"]}
    ckeys = [company_key(c) for c in companies]
    # Abstention 1: no company, or a company that is not in the corpus
    if not ckeys or any(k not in keys_known for k in ckeys):
        return []
    # Abstention 2: a year the corpus does not cover
    ann_years = index["years"].get("annual_report", set()) or {2024, 2025}
    if year is not None:
        lo, hi = min(ann_years) - 1, max(ann_years) + 2
        if year < lo or year > hi:
            return []
        if year > max(ann_years) and doc_type == "annual_report":
            return []
    # Abstention 3: an annual-report question about something the corpus never mentions
    if doc_type == "annual_report" and _missing_terms(index, question, companies):
        return []
    qtoks = _query_tokens(question, companies)
    chunks = index["chunks"]
    if len(ckeys) == 1:
        keys = _target_docs(index, ckeys[0], year, doc_type)
        ranked = _ranked(index, keys, qtoks)
        return [chunks[i] for _, i in ranked[:MAX_RETRIEVED]]
    # comparison: retrieve for each company separately and interleave
    per = [[i for _, i in _ranked(index, _target_docs(index, k, year, doc_type), qtoks)] for k in ckeys]
    out, seen = [], set()
    for r in range(MAX_RETRIEVED):
        for lst in per:
            if r < len(lst) and lst[r] not in seen:
                seen.add(lst[r]); out.append(lst[r])
    return [chunks[i] for i in out[:MAX_RETRIEVED]]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
