"""Task 5 ablation: B0 (naive RAG) and V1..V6, each changing one component.

    python3 ablation.py                 # retrieval metrics only (no API calls)
    python3 ablation.py --generate      # also runs the fixed generator (needs DEEPSEEK_API_KEY)
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4

K = hw4.MAX_RETRIEVED


# ----------------------------------------------------------------------------- chunkers
def naive_chunks(file_name: str, html: str) -> list[Document]:
    """B0: get_text() + RecursiveCharacterTextSplitter + the required metadata."""
    soup = BeautifulSoup(html, "lxml")
    meta = hw4._doc_metadata(soup)
    text = soup.get_text()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return [Document(page_content=t, metadata={"source": file_name, **meta}) for t in splitter.split_text(text)]


# ----------------------------------------------------------------------------- retrievers
def ws_tokens(text: str) -> list[str]:
    return text.lower().split()


class Retriever:
    def __init__(self, chunks, tokenizer, use_filter=False, use_target=False, per_company=False, abstain=False):
        self.chunks, self.tok = chunks, tokenizer
        self.bm25 = BM25Okapi([tokenizer(c.page_content) for c in chunks])
        self.use_filter, self.use_target, self.per_company, self.abstain = use_filter, use_target, per_company, abstain
        self.index = hw4.build_index(chunks)

    def query_tokens(self, q, companies):
        if self.tok is ws_tokens:
            return ws_tokens(q)
        return hw4._query_tokens(q, companies)

    def top(self, q, companies, allowed=None, n=K):
        scores = self.bm25.get_scores(self.query_tokens(q, companies))
        idx = range(len(self.chunks)) if allowed is None else allowed
        return sorted(idx, key=lambda i: -scores[i])[:n]

    def allowed_for(self, ckey, year, doc_type):
        if self.use_target:
            keys = hw4._target_docs(self.index, ckey, year, doc_type)[:1]
        else:
            keys = [k for k in self.index["by_doc"] if k[0] == ckey]
        return [i for k in keys for i in self.index["by_doc"][k]]

    def __call__(self, q):
        if self.abstain:
            return hw4.retrieve(self.index, q)   # the full pipeline (V6 = final)
        p = hw4.parse_query(q)
        companies, year, doc_type = p["companies"], p["fiscal_year"], p["doc_type"]
        if not self.use_filter:
            return [self.chunks[i] for i in self.top(q, companies)]
        known = {k[0] for k in self.index["by_doc"]}
        ckeys = [k for k in (hw4.company_key(c) for c in companies) if k in known]
        if not ckeys:
            return [self.chunks[i] for i in self.top(q, companies)]
        if not self.per_company or len(ckeys) == 1:
            allowed = [i for k in ckeys for i in self.allowed_for(k, year, doc_type)]
            return [self.chunks[i] for i in self.top(q, companies, allowed)]
        per = [self.top(q, companies, self.allowed_for(k, year, doc_type)) for k in ckeys]
        out = []
        for r in range(K):
            for lst in per:
                if r < len(lst) and lst[r] not in out:
                    out.append(lst[r])
        return [self.chunks[i] for i in out[:K]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default="public_test")
    ap.add_argument("--generate", action="store_true")
    args = ap.parse_args()
    corpus = hw4.load_corpus(f"{args.data_folder}/corpus")
    questions = hw4.load_json(f"{args.data_folder}/questions.json")
    gt = hw4.load_json(f"{args.data_folder}/ground_truth.json")

    naive = [c for f, h in corpus.items() for c in naive_chunks(f, h)]
    ours = [c for f, h in corpus.items() for c in hw4.chunk_document(f, h)]
    configs = [
        ("B0", "naive RAG: get_text + RecursiveCharacterTextSplitter, whitespace BM25, top-5", naive, ws_tokens, {}),
        ("V1", "+ table_to_text and section-aware chunks with a contextual header", ours, ws_tokens, {}),
        ("V2", "+ tokeniser (punctuation, stemming), stop words, synonym expansion", ours, hw4._tokens, {}),
        ("V3", "+ metadata filtering on the companies from parse_query", ours, hw4._tokens, {"use_filter": True}),
        ("V4", "+ target document from fiscal year and doc type", ours, hw4._tokens, {"use_filter": True, "use_target": True}),
        ("V5", "+ per-company retrieval for comparisons", ours, hw4._tokens, {"use_filter": True, "use_target": True, "per_company": True}),
        ("V6", "+ abstention rules (= final hw4.py)", ours, hw4._tokens, {"abstain": True}),
    ]
    answerable = [q for q in questions if gt[q]["evidence"]]
    unanswerable = [q for q in questions if not gt[q]["evidence"]]
    fill = {}
    print("| Config | Change | Recall@5 | Kept | Rejected | Task 3 score | Accuracy |")
    print("|---|---|---|---|---|---|---|")
    for name, desc, chunks, tok, kw in configs:
        r = Retriever(chunks, tok, **kw)
        got = {q: r(questions[q]) for q in questions}
        recall = sum(hw4.retrieval_hit(got[q], gt[q]) for q in answerable) / len(answerable)
        kept = sum(bool(got[q]) for q in answerable) / len(answerable)
        rej = sum(not got[q] for q in unanswerable) / len(unanswerable)
        acc = "-"
        if args.generate:
            with ThreadPoolExecutor(8) as pool:
                ans = dict(zip(questions, pool.map(lambda q: hw4.generate(questions[q], got[q]), questions)))
            acc = f"{sum(hw4.answer_correct(ans[q], gt[q]) for q in questions) / len(questions):.1%}"
        print(f"| {name} | {desc} | {recall:.1%} | {kept:.1%} | {rej:.1%} | {10 * max(0, kept + rej - 1):.2f} | {acc} |")
        if args.generate:
            fill[f"ACC_{name}"] = acc
            if name == "V6":
                wrong = [f"{q} ({gt[q]['category']}: answered {ans[q]!r}, expected {gt[q]['answer']})"
                         for q in questions if not hw4.answer_correct(ans[q], gt[q])]
                fill["ERRORS_HERE"] = "; ".join(wrong) if wrong else "none"
    if args.generate:
        import pathlib
        p = pathlib.Path("README.md")
        text = p.read_text(encoding="utf-8")
        for k, v in fill.items():
            text = text.replace(k, v)
        p.write_text(text, encoding="utf-8")
        print("README.md updated with the accuracy column and the remaining errors.")


if __name__ == "__main__":
    main()
