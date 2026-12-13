# MurshidAI (مرشد)

[![tests](https://github.com/saadalharbii/murshid-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/saadalharbii/murshid-ai/actions/workflows/tests.yml)

A chatbot for Saudi students on scholarship in the UK. You ask a question in
Arabic or English, and it answers from what other students said in a Telegram
group between 2017 and 2025, with citations to the messages it used.

Live demo: https://murshiid-ai.streamlit.app

## How it works

1. The question is turned into an embedding and compared against a prebuilt
   index of 12,571 chat passages.
2. The top 10 matches are reranked and the best 5 are kept.
3. Claude writes an answer from those 5 passages only, in the language of the
   question, citing each one it uses.

Follow-up questions like "what about Manchester?" are rewritten into a full
question before searching. If the embedding service is down, the app falls
back to keyword search instead of failing.

There's no database. The index is a numpy file committed to the repo, so the
app loads it on startup and runs.

More detail on design choices is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Results

Tested on 28 questions the archive can answer and 8 it can't:

| Check | Result |
|---|---|
| Relevant passage in top 5 | 28 / 28 |
| Answered with citations | 27 / 28 |
| Citations to passages that don't exist | 0 |
| Out-of-scope questions declined | 8 / 8 |
| Relevant passage found with keyword fallback only | 24 / 28 |

I wrote the questions myself and it's a small set, so I use it to catch
regressions, not as a benchmark.

## Running it

Needs Python 3.10+, an Anthropic API key and a Voyage AI key.

```bash
pip install -r requirements.txt
cp .env.example .env        # add your keys
streamlit run streamlit_app.py
```

To rebuild the index after changing the data or chunking: `python ingest.py`

Tests and evals:

```bash
python -m pytest tests/ -q
ruff check . && mypy
python eval/run_eval.py
python eval/run_answer_eval.py
```

## Data

The source is a public Telegram group. The repo only includes a sample spread
across every year, since the full export is too big. Phone numbers, usernames,
emails and invite links are removed when messages are parsed.

Answers reflect what students told each other, not official advice.
