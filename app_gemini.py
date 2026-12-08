# MSIS 5193 - Project 2, Question 4
# Philip Anderson
#
# The Question 1 app redeveloped with a closed-source LLM: Google Gemini,
# called through the Gemini API (free tier, key from Google AI Studio).
#
# Setup:  pip install streamlit google-genai pypdf python-docx beautifulsoup4
#         Put the key in .streamlit/secrets.toml as  GEMINI_API_KEY = "..."
#         (or set the GEMINI_API_KEY environment variable)
# Run:    streamlit run app_gemini.py
#
# The document readers and the abbreviation-index logic are reused from app.py,
# so keep both files in the same folder. Only the model changes.

import streamlit as st
from google import genai

from app import (read_document, clean_text, get_secret, answer_question,
                 build_abbreviation_index, index_to_markdown)


class GeminiLLM:
    """Small wrapper so Gemini can be called the same way as the LangChain
    models in app.py:  llm.invoke(prompt).content"""

    class _Reply:
        def __init__(self, text):
            self.content = text

    def __init__(self, client, model):
        self.client, self.model = client, model

    def invoke(self, prompt):
        response = self.client.models.generate_content(model=self.model, contents=prompt)
        return self._Reply(response.text or "")


@st.cache_data(ttl=3600)
def list_gemini_models(api_key):
    """Ask the API which Gemini text models this key can use."""
    client = genai.Client(api_key=api_key)
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions and "gemini" in m.name:
            names.append(m.name.replace("models/", ""))
    # put Flash models (fast, on the free tier) first
    return sorted(names, key=lambda n: ("flash" not in n, "lite" in n, n))


def main():
    st.set_page_config(page_title="Input to AI (Gemini)", page_icon="✨")
    api_key = get_secret("GEMINI_API_KEY")

    with st.sidebar:
        st.header("Settings")
        if not api_key:
            api_key = st.text_input("Gemini API key", type="password")
        model = None
        if api_key:
            try:
                model = st.selectbox("Gemini model", list_gemini_models(api_key))
            except Exception as e:
                st.error(f"Could not list models: {e}")
        mode = st.radio("Task", ["Answer a question", "Abbreviation index"])

    st.title("Input to AI")
    st.caption("Powered by Google Gemini (closed-source LLM via API)")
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
    if not (api_key and model):
        st.warning("Enter a Gemini API key first.")
        return
    llm = GeminiLLM(genai.Client(api_key=api_key), model)

    if mode == "Answer a question":
        if not question.strip():
            st.warning("Please enter a question.")
            return
        with st.spinner("Thinking..."):
            response = answer_question(llm, question, context)
        st.header("AI Response:")
        st.write(response)
        return

    if not context:
        st.warning("Please upload an article first.")
        return
    bar = st.progress(0.0, "Reading abbreviations...")
    index, _ = build_abbreviation_index(llm, context, progress=bar.progress)
    bar.empty()
    st.header("AI Response:")
    st.markdown(index_to_markdown(index) or "No abbreviations found.")


if __name__ == "__main__":
    main()
