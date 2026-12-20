# 📝 LangChain: Summarize Text From YT or Website

A Streamlit application built with LangChain and Groq (`openai/gpt-oss-20b`) that extracts transcripts from YouTube videos or text from website URLs and generates a ~300-word summary.

## Project Files
- `app.py` — Streamlit web application for summarizing YouTube videos (`en`, `mr`, `hi` captions) and website URLs.
- `text_summarization.ipynb` — Jupyter notebook covering speech summarization, `PromptTemplate`, `LLMChain`, and PDF loading.
- `apjspeech.pdf` — Sample PDF document used in `text_summarization.ipynb`.
- `requirements.txt` — Python dependencies required to run the project.
- `.gitignore` — Specifies files and folders ignored by Git.

## Tech Stack & Dependencies
- `streamlit`
- `validators`
- `langchain-core`
- `langchain-groq`
- `langchain-community`
- `langchain-text-splitters`
- `youtube-transcript-api`
- `unstructured`

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
