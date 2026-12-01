# FTEC5660 HW4

run: `python3 hw4.py --data-folder public_test` (need `DEEPSEEK_API_KEY` in `.env`)
ablation: `python3 ablation.py --generate`

## Homework 4 solution

### Pipeline

```mermaid
flowchart LR
    H[html doc] --> M[metadata from h1 / subtitle]
    H --> T[table_to_text]
    H --> P[paragraphs]
    M --> C[chunks + header]
    T --> C
    P --> C
    C --> I[BM25 index]
    Q[question] --> PQ[parse_query]
    PQ --> A{abstain?}
    A -- yes --> E["[]"]
    A -- no --> TD[pick target doc]
    I --> TD
    TD --> R[BM25 top 5]
    R --> G[generator]
```

First I change every table into text. One row is one line, like `Revenue | 2025: 2,710.4 | 2024: 2,629.1`, and the caption is the first line because it has the unit. Then I get the company name, the year and the doc type from the top of each document. For chunking, one table is one chunk (if it is longer than 1500 characters, I cut it by rows). Normal text is put together by section. Every chunk has a small header `company | doc type FY | section`, so the generator knows where the number comes from. parse_query only uses rules and regex. It finds the company names in the question, the first year, and some keywords for the doc type (for example "earnings call", "rating", "target price", "forecast"). In retrieve, I first keep only the chunks of the company. Then I choose the right document: earnings call or research report if the question asks for it, otherwise the annual report of that year (2023 is in the FY2024 report). Then I use BM25 inside this document. For comparison questions I search each company one by one, so both companies are in the top 5. retrieve returns `[]` when the company is not in the corpus, when the year is not covered, or when the question has a word that is never in the corpus (like "lobbying"). I don't use the LLM in my code. One run only takes a few seconds.

### Ablation (public_test)

| Config | Change | Recall@5 | Kept | Rejected | Task 3 | Accuracy |
|---|---|---|---|---|---|---|
| B0 | naive RAG (get_text + RecursiveCharacterTextSplitter, whitespace BM25) | 21.7% | 100.0% | 0.0% | 0.00 | 48.3% |
| V1 | + table_to_text, chunk by section, chunk header | 76.1% | 100.0% | 0.0% | 0.00 | 81.7% |
| V2 | + better tokeniser (stemming, stop words, synonyms) | 41.3% | 100.0% | 0.0% | 0.00 | 53.3% |
| V3 | + filter by company (parse_query) | 100.0% | 100.0% | 0.0% | 0.00 | 100.0% |
| V4 | + choose doc by year / doc type | 100.0% | 100.0% | 0.0% | 0.00 | 100.0% |
| V5 | + search each company separately for comparisons | 100.0% | 100.0% | 0.0% | 0.00 | 98.3% |
| V6 | + abstention rules (final) | 100.0% | 100.0% | 100.0% | 10.00 | 100.0% |

B0 has 48.3% accuracy but only 21.7% recall. I think this is because the generator can still find the answer in some other chunks, and for some unanswerable questions it says NOT_FOUND by itself.

### Analysis

- B0 -> V1: this is the biggest change. With get_text, a table becomes many numbers without labels, so BM25 cannot find the number for "cash and cash equivalents". One row per line fixed most of the problem.
- V1 -> V2: recall went down (76% -> 41%). In V2 I remove the company names from the query, because I want the filter to handle them later. But there is no filter yet, so BM25 finds the right table of the wrong company. So the tokeniser only helps when it is used with V3.
- V2 -> V3: the company filter is the most important part, recall becomes 100%. BM25 cannot tell Northgate Robotics and Northgate Payments apart, because their tables look the same.
- V3 -> V4: no change on this test set. I thought it would help with 2024 / 2025 mistakes, but the generator already picked the right column because of the header and column names. I still keep it, because the context is cleaner (only one report).
- V4 -> V5: accuracy dropped from 100% to 98.3%, so one question became wrong. Recall did not change, so I think the other chunks in the top 5 changed a bit and the generator answered differently. I still keep this step, because in another corpus one company could take all 5 places.
- V5 -> V6: abstention gets the Task 3 points. Companies not in the corpus (Halcyon Air Cargo, Kestrel Microdevices, ...) are found by the company check. FY2021 and FY2022 are found by the year check. Lobbying, churn, carbon offsets and largest customer are found by the "word not in corpus" rule.

### Error analysis

There are no wrong answers on public_test now (see results.csv). But some things may go wrong on the private set. The "word not in corpus" rule is quite simple. If the words of a missing item appear somewhere else, it will not reject the question. It may also reject a normal question if the question uses a strange word. Finding unknown companies depends on capital letters and "'s" or the same first word, so a very new company name may not be found. Also parse_query only takes the first year in the question.

## Reflection (Task 6)

If everyone has a strong AI agent in ten years, I think the difference between people will not be how much work they can do. It will be their judgment and if other people can trust them. I want to be a person who can see when an answer looks wrong and check it, not just copy what the AI says. This homework is a small example of this. The LLM was fixed, and my job was to decide what it can see.

Most of my goals will still be important. I am interested in AI for health, and in this area people still need to decide what is safe and correct. I also teach maths to students. AI can give them the answer, but helping them really understand it is still a job for a person.

Outside of work, I want people to know me as someone who is reliable and easy to work with, and a good friend. Some things I still want to do by myself even if AI can do them: understand the maths, train for sports (AI can't train for you), and have difficult talks with people.

Skills that will still be useful: asking good questions, knowing a field well enough to check the AI, explaining things to people, and taking responsibility. If my value is not about my work output anymore, then I think it is about what I care about and how I treat other people.

What I will do from tomorrow: try a problem by myself before I ask AI, check the AI answers that I use, and spend some of the saved time with people, not only on more work.
