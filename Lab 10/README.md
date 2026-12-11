# Lab 10 — Agentic AI: A Three-Agent Writing Crew

## What this lab is

`Lab_10_Agentic_AI.ipynb` builds a multi-agent pipeline in the same three-role shape as the reference implementation (Researcher → Writer → Fact-Check Editor):

```
topic ──►  Researcher  ──report──►  Writer  ──article──►  Fact-Check Editor  ──► final article
           (gathers facts)         (writes 4 paragraphs)   (checks every claim)
```

Topic: **"How large language models work"** — chosen because its core facts are stable, so an offline source pack stays correct.

## How it runs here (offline-safe)

The full CrewAI version needs `crewai` + a Gemini API key (`GOOGLE_API_KEY`) + a Serper search key (`SERPER_API_KEY`). None of those are available in this environment, so the notebook:

1. Checks for `crewai` and both keys and reports what is missing.
2. Runs the **same three agents as plain-Python functions** (`researcher`, `writer`, `editor`) over a small built-in source pack of 8 dated, sourced facts. No network call, no API key.
3. Defines the full CrewAI crew (same roles/goals/handover, Gemini LLM, Serper search tool) behind an `if FULL_CREWAI:` guard, ready to run once the keys are set.

## Results (executed 2026-12-06)

- Researcher: 8 sourced facts on the topic.
- Writer: 4-paragraph article, every sentence tagged `[FACT]` (from the report) or `[OPINION]` (labelled judgement).
- Editor, round 1: checked 11 sentences — **11 passed, 0 flagged**.
- Editor, round 2 (Writer deliberately adds an invented "fact": GPT-4 trained on exactly 10 trillion tokens for precisely $100M): **1 unsupported sentence flagged and removed**; corrected article keeps 11 sentences and no longer contains the invented claim.
- Full CrewAI crew: **not run** — `crewai` not installed, no API keys. The notebook states this and shows exactly what it would need.

## Live frontend

Open the live Lab 10 frontend (no install needed): https://lab9-lab10-ai-frontend-rehmanchaudhary.vercel.app/#lab10

Press **Run crew** and the Researcher report, Writer article, Editor verdicts and final corrected article appear on the page. It runs the same offline pipeline in the browser, so no API key is needed.

## Frontend (Streamlit app, local alternative)

`app.py` in this folder is a Streamlit frontend for the same three-agent crew: enter a topic (and optionally your own facts, one per line), press **Run crew**, and the Researcher report, Writer article, and Editor verdicts + final corrected article are shown in separate sections. A demo checkbox makes the Writer sneak in the unsupported GPT-4 claim so you can watch the Editor catch it. It runs the offline pipeline, so no API key is needed; the CrewAI guard status is shown in the sidebar.

Run it from the repository root:

```bash
pip install -r "Lab 10/requirements.txt"
streamlit run "Lab 10/app.py"
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## How to run the notebook

```bash
jupyter nbconvert --to notebook --execute --inplace Lab_10_Agentic_AI.ipynb
```

Requires only `numpy` and `matplotlib` (for the attention-free parts; the notebook itself uses only the standard library plus `re`). No download, no API key.

To run the full CrewAI version instead:

```bash
pip install crewai crewai-tools
export GOOGLE_API_KEY=<Gemini key>
export SERPER_API_KEY=<Serper key>
# then re-run the notebook; Section 7 executes the live crew
```

## Reference note

Structure only (Researcher → Writer → Fact-Check Editor, no-search Writer, hallucination demo) follows the Arham Lab 10 reference. All code, text and the source pack here were written from scratch; nothing was copied.
