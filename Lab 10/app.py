"""Lab 10 frontend — Agentic AI: a three-agent writing crew (Streamlit).

Run from the repository root:

    pip install -r "Lab 10/requirements.txt"
    streamlit run "Lab 10/app.py"

This is the frontend for Lab_10_Agentic_AI.ipynb. It reuses the same
offline-safe pipeline as the notebook:

    topic -> Researcher -> Writer -> Fact-Check Editor -> final article

No API key is needed: the Researcher works from a built-in source pack
(or facts you paste in), the Writer only uses facts from the Researcher's
report and tags every sentence [FACT] / [OPINION], and the Editor checks
each [FACT] sentence against the report and removes unsupported claims.

The full CrewAI version (live LLM + web search) still needs `crewai`
plus GOOGLE_API_KEY and SERPER_API_KEY; it is reported in the sidebar
and never runs without them. Nothing here hard-codes a key.
"""

import os
import re

TOPIC = "How large language models work"

# Built-in source pack (offline stand-in for a web search) — same facts
# as the notebook. Each note is a fact with its source label.
SOURCE_PACK = [
    ("A large language model (LLM) is a neural network trained to predict the next "
     "token (word piece) in a sequence of text.", "Standard textbook definition"),
    ("LLMs are built on the Transformer architecture, introduced in the 2017 paper "
     "'Attention Is All You Need' by Vaswani et al.", "Vaswani et al., 2017"),
    ("Training happens in two main stages: large-scale pre-training on text, then "
     "fine-tuning (often with human feedback, RLHF) to follow instructions.",
     "Standard training pipeline"),
    ("The Transformer uses self-attention, which lets every token weigh the "
     "relevance of every other token in the context window.", "Vaswani et al., 2017"),
    ("GPT-3, released by OpenAI in 2020, has 175 billion parameters and was one of "
     "the first LLMs widely discussed outside research.", "Brown et al., 2020"),
    ("LLMs can produce fluent text that is factually wrong; this is called "
     "hallucination, and it is why outputs need checking.", "Widely documented limitation"),
    ("Context window is the amount of text a model can consider at once; longer "
     "windows let a model use more of a conversation or document.", "Standard concept"),
    ("Transformers process text in parallel during training, unlike earlier "
     "recurrent models (RNNs/LSTMs) which processed tokens one at a time.",
     "Vaswani et al., 2017"),
]

UNSUPPORTED_CLAIM = ("GPT-4 was trained on exactly 10 trillion tokens and cost "
                     "precisely 100 million dollars to train [FACT].")


def crewai_status():
    """Report whether the full CrewAI version could run (guard check)."""
    try:
        __import__("crewai")
        has_crewai = True
    except ImportError:
        has_crewai = False
    status = {
        "crewai installed": has_crewai,
        "GOOGLE_API_KEY set": bool(os.environ.get("GOOGLE_API_KEY")),
        "SERPER_API_KEY set": bool(os.environ.get("SERPER_API_KEY")),
    }
    status["full CrewAI can run"] = all(status.values())
    return status


# --------------------------------------------------------------------------
# Agent 1 — Senior Researcher
# --------------------------------------------------------------------------
def researcher(topic, sources):
    """Turn the source pack into a structured, sourced report."""
    lines = [f"RESEARCH REPORT — {topic}", "=" * (18 + len(topic)), ""]
    lines.append("Key findings (each with its source):")
    for i, (fact, src) in enumerate(sources, 1):
        lines.append(f"  {i}. {fact}  [Source: {src}]")
    lines.append("")
    lines.append("Scope note: this report only covers what the sources above state. "
                 "Anything not in this report is NOT verified research.")
    return {"topic": topic, "facts": list(sources), "report": "\n".join(lines)}


# --------------------------------------------------------------------------
# Agent 2 — Senior Writer
# --------------------------------------------------------------------------
def writer(research, add_unsupported_claim=False):
    """Write an article using ONLY facts from the research report.

    For the built-in LLM source pack this produces the same 4-paragraph
    article as the notebook. For user-supplied facts it assembles the
    facts into paragraphs, tagging every sentence [FACT] / [OPINION].
    """
    facts = [f for f, _ in research["facts"]]
    is_builtin = facts == [f for f, _ in SOURCE_PACK]

    if is_builtin:
        paragraphs = [
            "Large language models (LLMs) are neural networks trained to predict the "
            "next token in a sequence of text [FACT]. They are built on the Transformer "
            "architecture, introduced in the 2017 paper 'Attention Is All You Need' [FACT]. "
            "In my view, this simple training objective is what makes LLMs so surprisingly "
            "versatile [OPINION].",
            "The Transformer's key idea is self-attention, which lets every token weigh "
            "the relevance of every other token in the context window [FACT]. Unlike "
            "earlier recurrent models, which processed tokens one at a time, Transformers "
            "process text in parallel during training [FACT]. That parallelism is, I think, "
            "the main reason LLMs could be scaled up so far [OPINION].",
            "Training happens in two main stages: large-scale pre-training on text, then "
            "fine-tuning — often with human feedback — to follow instructions [FACT]. "
            "GPT-3, released by OpenAI in 2020 with 175 billion parameters, was one of the "
            "first LLMs widely discussed outside research [FACT].",
            "LLMs can produce fluent text that is factually wrong, a problem known as "
            "hallucination, and that is why their outputs need checking [FACT]. The context "
            "window — the amount of text a model can consider at once — limits how much of "
            "a conversation or document it can use [FACT]. Used carefully, with a human "
            "checking the output, LLMs are a powerful drafting tool [OPINION].",
        ]
    else:
        # Generic assembly for user-supplied facts: 2 facts per paragraph.
        paragraphs = []
        for i in range(0, len(facts), 2):
            chunk = facts[i:i + 2]
            sentences = []
            for fact in chunk:
                text = fact.strip().rstrip(".")
                sentences.append(f"{text} [FACT].")
            paragraphs.append(" ".join(sentences))
        paragraphs.append(
            "In my view, the points above are the key things to take away "
            f"about {research['topic']} [OPINION].")

    if add_unsupported_claim:
        paragraphs[-2 if len(paragraphs) > 1 else -1] += " " + UNSUPPORTED_CLAIM
    return "\n\n".join(paragraphs)


# --------------------------------------------------------------------------
# Agent 3 — Fact-Check Editor
# --------------------------------------------------------------------------
_STOP = set("the a an and or of to in is are was were it its this that with "
            "for on as by at from be been has have had not but".split())


def _content_words(text):
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-']+", text.lower())
            if w not in _STOP and len(w) > 2}


def editor(article, research):
    """Check each sentence against the research report.

    Returns (verdicts, corrected_article). A [FACT] sentence is supported
    if most of its content words appear in the report's facts; [OPINION]
    sentences are allowed because they are labelled as opinion.
    """
    report_words = set()
    for fact, _ in research["facts"]:
        report_words |= _content_words(fact)

    sentences = [s.strip() for s in
                 re.split(r"(?<=[.!])\s+", article.replace("\n", " ")) if s.strip()]
    verdicts, kept = [], []
    for sent in sentences:
        tagged = sent[:-1] if sent.endswith(".") else sent
        if tagged.endswith("[OPINION]"):
            verdicts.append((sent, "OPINION — allowed (labelled as opinion)"))
            kept.append(sent)
        elif tagged.endswith("[FACT]"):
            claim = tagged[:-len("[FACT]")].strip()
            words = _content_words(claim)
            overlap = (len(words & report_words) / len(words)) if words else 0
            if overlap >= 0.5:
                verdicts.append((sent, "SUPPORTED by the research report"))
                kept.append(sent)
            else:
                verdicts.append((sent, "UNSUPPORTED — not in the research report"))
        else:
            verdicts.append((sent, "UNLABELLED — no [FACT]/[OPINION] tag"))
    return verdicts, " ".join(kept)


def run_crew(topic, custom_facts=None, add_unsupported_claim=False):
    """Run Researcher -> Writer -> Editor and return every stage's output."""
    if custom_facts:
        sources = [(fact, "User-supplied fact") for fact in custom_facts]
    else:
        sources = SOURCE_PACK
    research = researcher(topic, sources)
    article = writer(research, add_unsupported_claim=add_unsupported_claim)
    verdicts, corrected = editor(article, research)
    return {
        "research": research,
        "article": article,
        "verdicts": verdicts,
        "corrected": corrected,
    }


# --------------------------------------------------------------------------
# Streamlit frontend
# --------------------------------------------------------------------------
def main():
    import streamlit as st

    st.set_page_config(page_title="Lab 10 — Three-Agent Writing Crew",
                       page_icon="🤖", layout="wide")
    st.title("🤖 Lab 10 — Agentic AI: Three-Agent Writing Crew")
    st.markdown(
        "**Researcher → Writer → Fact-Check Editor.** Enter a topic, press "
        "**Run crew**, and watch each agent hand its work to the next. "
        "This frontend runs the same offline pipeline as "
        "`Lab_10_Agentic_AI.ipynb` — no API key needed.")

    with st.sidebar:
        st.header("How it runs")
        st.markdown(
            "- **Offline version (this page):** plain-Python agents over a "
            "built-in source pack, or facts you paste below.\n"
            "- **Full CrewAI version:** live LLM + web search. It needs "
            "`crewai` + `GOOGLE_API_KEY` + `SERPER_API_KEY` and only runs "
            "when all three are present (guard below).")
        st.subheader("CrewAI guard check")
        for name, ok in crewai_status().items():
            st.write(f"{'✅' if ok else '❌'} {name}: {ok}")

    topic = st.text_input("Topic", value=TOPIC)
    custom_text = st.text_area(
        "Your own facts (optional, one fact per line)",
        placeholder="Leave empty to use the built-in source pack on LLMs.\n"
                    "Or paste your own facts here and the crew will use only those.",
        height=120)
    add_claim = st.checkbox(
        "Demo: Writer sneaks in an unsupported claim (Editor should catch it)",
        value=False)

    if st.button("▶ Run crew", type="primary"):
        if not topic.strip():
            st.error("Please enter a topic first.")
            return
        custom_facts = [line.strip() for line in custom_text.splitlines()
                        if line.strip()] or None
        with st.spinner("Crew is working: Researcher → Writer → Editor…"):
            result = run_crew(topic.strip(), custom_facts,
                              add_unsupported_claim=add_claim)

        st.header("1️⃣ Researcher — structured report")
        st.text(result["research"]["report"])

        st.header("2️⃣ Writer — article draft")
        st.markdown(result["article"].replace("\n\n", "\n\n"))

        st.header("3️⃣ Fact-Check Editor — verdicts")
        verdicts = result["verdicts"]
        n_ok = sum(1 for _, v in verdicts
                   if v.startswith("SUPPORTED") or v.startswith("OPINION"))
        n_bad = len(verdicts) - n_ok
        col1, col2, col3 = st.columns(3)
        col1.metric("Sentences checked", len(verdicts))
        col2.metric("Passed", n_ok)
        col3.metric("Flagged & removed", n_bad)
        for sent, verdict in verdicts:
            icon = "✅" if verdict.startswith(("SUPPORTED", "OPINION")) else "🚩"
            st.markdown(f"{icon} **{verdict}**\n\n> {sent}")

        st.header("✅ Final corrected article")
        st.markdown(result["corrected"])
        if add_claim:
            st.info("Demo check: the invented GPT-4 claim is "
                    + ("still present ❌" if "10 trillion tokens" in result["corrected"]
                       else "gone from the final article ✅ — the Editor caught it."))


if __name__ == "__main__":
    main()
