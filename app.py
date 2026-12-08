# MSIS 5193 - Project 2, Questions 1-3
# Philip Anderson
#
# Web app that accepts a question and an optional document (TXT, PDF, DOCX or HTML)
# and uses an open-source LLM to answer the question with the document
# as context. It also has an "Abbreviation index" mode (Question 2).
#
# Two ways to reach the open-source model:
#   * Ollama (local)       - Meta's Llama 3.2 runs on your own computer (needs macOS 14+)
#   * Groq (hosted)        - OpenAI's open-weight gpt-oss-20b (Apache 2.0 license),
#                            served through Groq's free API; no local install needed,
#                            and the app also works once deployed (Question 3)
#
# Run with Groq:  export GROQ_API_KEY="your-key"
#                 python3 -m streamlit run app.py
# Run with Ollama: ollama pull llama3.2, then the same streamlit command

import io
import os
import re

import streamlit as st

# ---------------------------------------------------------------------------
# 1. Reading the uploaded document
# ---------------------------------------------------------------------------

def read_document(uploaded_file):
    """Return the plain text of an uploaded .txt, .pdf, .docx or .html file."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if name.endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:                      # keep text that lives in tables
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts)

    if name.endswith((".html", ".htm")):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(data, "html.parser")
        for tag in soup(["script", "style"]):          # drop code, keep visible text
            tag.decompose()
        return soup.get_text(separator="\n")

    # plain text (.txt or anything else) - try UTF-8 first, then Latin-1
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def clean_text(text):
    """Re-join words hyphenated across line breaks and collapse whitespace."""
    text = text.replace("­", "")                  # soft hyphens from PDFs
    text = re.sub(r"-\s*\n\s*(?=[a-z])", "", text)     # "techno-\nlogy" -> "technology"
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# 2. The LLM
# ---------------------------------------------------------------------------

def get_secret(key):
    """Read a key from Streamlit secrets or environment variables (None if absent)."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key)


def get_llm(backend, model):
    if backend == "Ollama (local)":
        from langchain_ollama import ChatOllama
        # num_ctx raises Ollama's default context window so whole articles fit
        return ChatOllama(model=model, temperature=0, num_ctx=16384)
    from langchain_groq import ChatGroq
    return ChatGroq(model=model, temperature=0, api_key=get_secret("GROQ_API_KEY"))


def answer_question(llm, question, context):
    prompt = (
        "Answer the question based on the context below. "
        "If the context is empty, answer the question directly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    return llm.invoke(prompt).content


# ---------------------------------------------------------------------------
# 3. Question 2: abbreviation index
#    Step 1 (regex):  find every "... (XYZ)" in the text - these are candidates.
#    Step 2 (LLM):    for each candidate snippet, the LLM decides whether the
#                     parentheses hold an abbreviation and, if so, which words
#                     before it are the full term.
#    Step 3 (Python): parse the "ABBR: full term" lines, drop duplicates and
#                     anything that was not a real candidate, and sort.
#    Sending short snippets instead of the whole article keeps every request
#    small, so it works with a small local model and with free API limits.
# ---------------------------------------------------------------------------

PAREN = re.compile(r"\(([^()]{1,20})\)")


def candidate_abbreviation(inside):
    """Turn the text inside parentheses into an abbreviation, or None."""
    a = inside.strip()
    if re.match(r"^[A-Z]\.\s", a):                      # author initials, e.g. (X. Lian)
        return None
    a = re.sub(r"(’s|'s)$", "", a)                      # (SEC's) -> SEC
    a = re.sub(r"\s+[a-z]+$", "", a)                    # (IPC codes) -> IPC
    if re.search(r"[,/_=]", a):                         # math, e.g. (X, Y) or (P /xP)
        return None
    a = re.sub(r"^([A-Z]) ([A-Z]{2,})$", r"\1\2", a)    # PDF kerning: (V AR) -> VAR
    if len(a.split()) > 2:
        return None
    if sum(c.isupper() for c in a) < 2:                 # needs 2+ capital letters
        return None
    if re.fullmatch(r"[A-Z][a-z]+ [A-Z][a-z]+", a):     # two plain words, e.g. (Royal Dutch)
        return None
    if a.endswith("s") and a[:-1].isupper():            # plural: (IPOs) -> IPO
        a = a[:-1]
    return a


def find_candidates(text):
    """Return [(abbreviation, snippet)] in order of first appearance."""
    seen, out = set(), []
    for m in PAREN.finditer(text):
        abbr = candidate_abbreviation(m.group(1))
        if not abbr or abbr in seen:
            continue
        seen.add(abbr)
        before = text[max(0, m.start() - 160):m.start()]
        before = before.split(" ", 1)[-1] if len(before) == 160 else before
        out.append((abbr, f"{before.strip()} ({m.group(1)})"))
    return out


ABBR_PROMPT = """You are building an abbreviation index for a scientific article.
Abbreviations in the article are written as "full term (ABBREVIATION)".
Below are numbered snippets; each ends with text in parentheses.

For EACH snippet:
- If the parentheses contain an abbreviation of words that come right before it,
  write one line:  ABBREVIATION: full term
  Copy the full term from the snippet, in lowercase unless it is a proper name.
- If the parentheses are NOT an abbreviation (a company name, a person, a citation,
  a year, a ticker), write:  ABBREVIATION: SKIP

Write only those lines, nothing else.

Snippets:
{snippets}
"""

LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])?\s*\**([^:*]{1,20}?)\**\s*:\s*(.+?)\s*$")


def build_abbreviation_index(llm, text, batch_size=12, progress=None):
    candidates = find_candidates(text)
    valid = {a for a, _ in candidates}
    index = {}
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        snippets = "\n".join(f"{i + 1}. ...{snip}" for i, (_, snip) in enumerate(batch))
        reply = llm.invoke(ABBR_PROMPT.format(snippets=snippets)).content
        for line in reply.splitlines():
            m = LINE.match(line)
            if not m:
                continue
            abbr, term = m.group(1).strip(), m.group(2).strip().strip('."')
            if abbr in valid and abbr not in index and "SKIP" not in term.upper():
                index[abbr] = term
        if progress:
            progress(min(1.0, (start + batch_size) / max(1, len(candidates))))
    return dict(sorted(index.items(), key=lambda kv: kv[0].lower())), candidates


def index_to_markdown(index):
    return "\n".join(f"- {a}: {t}" for a, t in index.items())


# ---------------------------------------------------------------------------
# 4. The interface
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Input to AI", page_icon="🤖")

    with st.sidebar:
        st.header("Settings")
        backend = st.radio("Open-source LLM served by",
                           ["Ollama (local)", "Groq (hosted open model)"],
                           index=0 if not get_secret("GROQ_API_KEY") else 1)
        if backend == "Ollama (local)":
            model = st.text_input("Ollama model", "llama3.2")
        else:
            model = st.text_input("Groq model", "openai/gpt-oss-20b")
            if not get_secret("GROQ_API_KEY"):
                st.warning("Add GROQ_API_KEY to the app's secrets to use Groq.")
        mode = st.radio("Task", ["Answer a question", "Abbreviation index"])

    st.title("Input to AI")
    question = st.text_input(
        "Enter your question:",
        "Generate an abbreviation index for this article."
        if mode == "Abbreviation index" else "")
    uploaded = st.file_uploader("Upload attachment:",
                                type=["txt", "pdf", "docx", "html", "htm"])

    context = ""
    if uploaded is not None:
        context = clean_text(read_document(uploaded))
        st.caption(f"Loaded {uploaded.name}: {len(context.split()):,} words")

    if not st.button("Submit"):
        return
    llm = get_llm(backend, model)

    if mode == "Answer a question":
        if not question.strip():
            st.warning("Please enter a question.")
            return
        with st.spinner("Thinking..."):
            response = answer_question(llm, question, context)
        st.header("AI Response:")
        st.write(response)
        return

    # Abbreviation index
    if not context:
        st.warning("Please upload an article first.")
        return
    bar = st.progress(0.0, "Reading abbreviations...")
    index, candidates = build_abbreviation_index(llm, context, progress=bar.progress)
    bar.empty()
    st.header("AI Response:")
    st.subheader(f"Abbreviation index - {uploaded.name}")
    st.markdown(index_to_markdown(index) or "No abbreviations found.")
    st.download_button("Download index (.txt)", index_to_markdown(index),
                       file_name=uploaded.name.rsplit(".", 1)[0] + "_abbreviations.txt")
    with st.expander(f"Candidates found in the text ({len(candidates)})"):
        for abbr, snip in candidates:
            st.write(f"**{abbr}** - ...{snip}")


if __name__ == "__main__":
    main()
