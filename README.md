# FTEC5660 Homework 4 — Retrieval for RAG over company reports

Run: `python3 hw4.py --data-folder public_test` (needs `DEEPSEEK_API_KEY` in `.env`).
Ablation: `python3 ablation.py --generate`.

## Homework 4 solution

### Pipeline

```mermaid
flowchart LR
    H[HTML document] --> M[Metadata from cover / h1 / subtitle<br/>company, fiscal_year, doc_type]
    H --> W[Walk HTML in order<br/>h2/h3 = section title]
    W --> T[table_to_text<br/>caption + 'row | col: value' lines]
    W --> P[Paragraphs / lists]
    T --> C[Chunks ≤1,500 chars<br/>one table per chunk, split by rows<br/>prose grouped by section ~1,200 chars<br/>header: company | doc type FY | section]
    P --> C
    M --> C
    C --> I[build_index<br/>BM25 k1=1.2 b=0.5 on stemmed tokens<br/>+ chunk ids by company, doc_type, year]
    Q[Question] --> PQ[parse_query (rules)<br/>companies, fiscal_year, doc_type]
    PQ --> A{Abstain?<br/>unknown company /<br/>year not covered /<br/>term absent from corpus}
    A -- yes --> E[return []  → NOT_FOUND]
    A -- no --> TD[Target document per company<br/>doc_type, else annual report of year<br/>FY2023 → FY2024 report]
    I --> TD
    TD --> R[BM25 inside target docs<br/>comparison: per company, interleaved]
    R --> G[top-5 chunks → fixed generator]
```

**Description.** *Parsing:* every `<table>` is turned into one line per row, `row label | column header: value | ...`, with the caption (which holds the unit) as the first line, so each number stays next to its row and year; section rows such as "Current assets" stay on their own line so they never mix with another label. *Metadata:* company, fiscal year and doc type come from the cover — the `<h1>` legal name (legal suffix and ticker stripped), "Annual Report 2025", "Full Year 2025 Earnings Conference Call" or "FY2025 results review"; a research report is recognised by its broker line. *Chunking:* the document is walked in order with h2/h3 as section titles; each table becomes its own chunk (split by rows with the caption repeated if longer than 1,500 characters), and prose is grouped within a section up to ~1,200 characters. Every chunk starts with a short contextual header (`company | doc type FY | section`) so that both BM25 and the generator know where a figure comes from. *Query parsing* is rule-based: companies are matched against the corpus company list (with a guard so that "Northgate Robotics" does not match "Northgate Robotic Systems"), unknown companies are capitalised multi-word names that are possessive or share a first word with a corpus company, brokers/auditors seen in the corpus are excluded; the year is the first `FYyyyy` or `yyyy`; the doc type follows keywords (earnings call → earnings_call; rating, target price, forecast, estimate, results review, broker name → research_report). *Retrieval:* lexical BM25 over stemmed tokens with stop words removed and a few synonyms, but scored **only inside the target document(s) of each company**: the doc type for earnings calls and research reports, otherwise the annual report of the year asked (FY2023 figures live in the FY2024 report), with the following report as a down-weighted fallback. For comparisons, each company is retrieved separately and the results are interleaved so both appear in the top 5. *Abstention:* return `[]` if a named company is not in the corpus, if the year is outside the covered range (annual reports cover FY2023–FY2025; forecasts up to FY2027), or if an annual-report question contains a content word whose stem never occurs anywhere in the corpus (e.g. "lobbying", "churn"). No LLM is used anywhere in our code, so runs are deterministic, take < 30 s, and cost nothing besides the generator.

### Ablation (public_test)

Each row changes one component relative to the row above. Recall@5 is over the 46 answerable questions; Kept/Rejected as in Task 3; Accuracy is end-to-end (Task 4) with the fixed generator.

| Config | Change | Recall@5 | Kept | Rejected | Task 3 score | Accuracy |
|---|---|---|---|---|---|---|
| B0 | naive RAG: get_text + RecursiveCharacterTextSplitter, whitespace BM25, top-5 | 21.7% | 100.0% | 0.0% | 0.00 | 48.3% |
| V1 | + table_to_text and section-aware chunks with a contextual header | 76.1% | 100.0% | 0.0% | 0.00 | 81.7% |
| V2 | + tokeniser (punctuation, stemming), stop words, synonym expansion | 41.3% | 100.0% | 0.0% | 0.00 | 53.3% |
| V3 | + metadata filtering on the companies from parse_query | 100.0% | 100.0% | 0.0% | 0.00 | 100.0% |
| V4 | + target document from fiscal year and doc type | 100.0% | 100.0% | 0.0% | 0.00 | 100.0% |
| V5 | + per-company retrieval for comparisons | 100.0% | 100.0% | 0.0% | 0.00 | 98.3% |
| V6 | + abstention rules (= final hw4.py) | 100.0% | 100.0% | 100.0% | 10.00 | 100.0% |

Final `hw4.py` on public_test: Task 1.1 100%, Task 1.2 100% of documents pass, Task 2.1 100%, Task 2.2 100%, recall@5 100%, kept 100% / rejected 100%, answer accuracy 100.0%.

### Analysis

- **B0 → V1 (table_to_text + structured chunks): the largest single gain (21.7% → 76.1% recall).** With `get_text()` a table becomes a column of numbers separated from their labels, and the splitter cuts through tables, so the chunk with "Cash and cash equivalents" often does not contain its value. Keeping each value on the line of its row label and year, one table per chunk, and putting the company/doc-type header into the chunk text lets BM25 match "Northgate Robotics … cash and cash equivalents" to the right chunk.
- **V1 → V2 (better tokeniser) lowers recall (76.1% → 41.3%) on its own.** This is instructive: the V2 query builder removes company names from the query (they are meant to be handled by the metadata filter), so without the filter BM25 no longer knows which company is asked and returns the right table of the wrong company. The tokeniser is still useful — stemming joins "borrowing"/"borrowings" and "headquartered"/"Headquarters", and punctuation-aware tokens match "2,710.4" — but only once the company is enforced by metadata. In other words, the components are not independent; lexical matching should do the *what*, metadata the *who* and *when*.
- **V2 → V3 (metadata filtering by company): recall 100%.** BM25 cannot tell Northgate Robotics from Northgate Payments or Brightwater Software from Brightwater Energy (shared words, identical table layouts); an exact filter on the `company` metadata removes the whole class of wrong-company errors.
- **V3 → V4 (target document by year and doc type)** leaves recall unchanged on this set (the right chunk was already in the top 5) but changes *what else* is in the top 5: without it the context mixes the FY2024 and FY2025 reports, the earnings call (rounded "about USD 2.4 billion") and the research report's estimates, which gives the generator chances to pick a rounded or wrong-year figure. Restricting to the document that holds the year asked (FY2023 → FY2024 report) makes the context unambiguous; see the accuracy column.
- **V4 → V5 (per-company retrieval for comparisons)**: with a joint filter over both companies, the five chunks can all come from one company when its tables score higher; retrieving per company and interleaving guarantees evidence for both sides.
- **V5 → V6 (abstention)**: Task 3 goes from 0 to 10 points. All 14 unanswerable questions are caught: unknown companies (Halcyon Air Cargo, Northgate Robotic Systems, Kestrel Microdevices, Brightwater Mining, Orchid Bay Resorts) by the company check, FY2021/FY2022 by the year range, and undisclosed figures (lobbying, carbon offsets, churn, largest customer) by the "content word absent from the corpus" check — without rejecting any answerable question.

### Error analysis

Remaining errors on public_test: none (see `results.csv`). Risks for the private set: (1) the absent-term abstention rule is a heuristic — an undisclosed figure described only with words that do appear elsewhere in the corpus (e.g. "largest customer" if "customer" and "largest" both occur) would not be caught, and an unusual synonym in an answerable question could cause a false rejection; an LLM answerability check on the retrieved chunks would be the next step. (2) Unknown-company detection relies on capitalisation plus a possessive or a first word shared with a corpus company; an unknown company that is neither (and appears next to a corpus company) could be missed, so the question would be answered about the other company. (3) Query parsing takes the first year in the question; a question naming two years would need decomposition.

## Reflection (Task 6)

*(Draft — edit to make it yours.)*

In a world where everyone has a capable personal agent, I want to be someone whose judgment can be trusted: a person who knows which question is worth asking, can tell when an answer is wrong, and takes responsibility for the decision that follows. This homework is a small example — the generator was fixed, and everything that mattered was deciding what it should see and when it should say "I don't know".

Some of my ambitions would matter even more. I study AI and health informatics because I want evidence-based tools to reach patients and clinicians safely; agents make building easier, but someone still has to define what "correct" and "safe" mean and to check it. Teaching would also still matter. When I tutor students in maths, the goal is not the answer to the exercise, which any agent can give, but the moment the student understands it — that cannot be outsourced.

Beyond productivity I would like to be known as someone who is honest, patient and kind: a good teammate, a teacher who believed in his students, a person who shows up for friends and family. I am willing to struggle for things whose value lies in the struggle: understanding a proof or an algorithm myself instead of only reading the generated solution, practising a sport where the only way to improve is many hours of training, writing in my own words, and having difficult conversations with people instead of letting a tool draft them.

The skills that stay valuable are the ones closest to people and to reality: asking good questions, domain knowledge deep enough to evaluate an agent's output, taste, the ability to explain, and the willingness to be accountable. If my value is no longer defined by what I can produce, I will define myself by what I care about, how I treat people, and what I choose to learn.

What I will start doing differently tomorrow: before asking an agent, write down my own first attempt; verify every AI answer I rely on against a source; and spend more of the time agents save me with people — students, teammates, family — rather than on more output.
