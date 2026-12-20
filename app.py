import time, validators, streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

## Helper to call Groq safely and auto-retry if free-tier TPM (8,000/min) is hit
def safe_invoke(llm, text_prompt):
    for attempt in range(4):
        try:
            return llm.invoke(text_prompt).content
        except Exception as e:
            if "429" in str(e) or "rate_limit_exceeded" in str(e):
                time.sleep(30)  
            else:
                raise e
    raise RuntimeError("Rate limit persisted after multiple retries. Please wait 1 minute and try again.")

## Streamlit APP
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="📝")
st.title("📝 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

generic_url = st.text_input("URL", label_visibility="collapsed", placeholder="Enter YouTube or Website URL...")

prompt_template = """
Provide a clear, well-structured summary of the following content in about 300 words:
Content: {text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

if st.button("Summarize the Content from YT or Website"):
    clean_api_key = groq_api_key.strip().encode("ascii", "ignore").decode("ascii")
    clean_url = generic_url.strip()

    if not clean_api_key or not clean_url:
        st.error("Please provide both your Groq API Key and a URL.")
    elif not validators.url(clean_url):
        st.error("Please enter a valid YouTube or website URL.")
    else:
        try:
            with st.spinner("Fetching content and generating summary..."):
                llm = ChatGroq(model="openai/gpt-oss-20b", groq_api_key=clean_api_key)

                ## 1. Load YouTube transcript or Website text
                if "youtube.com" in clean_url or "youtu.be" in clean_url:
                    loader = YoutubeLoader.from_youtube_url(
                        clean_url,
                        add_video_info=False,
                        language=["en", "mr", "hi"]
                    )
                else:
                    loader = UnstructuredURLLoader(
                        urls=[clean_url],
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
                    )
                docs = loader.load()

                if not docs or not docs[0].page_content.strip():
                    st.warning("No transcript or readable text found for this URL.")
                else:
                    ## 2. Split into ~2,500-token chunks (up to 4 chunks = ~10,000 tokens covered)
                    splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=300)
                    chunks = splitter.split_documents(docs)[:4]

                    if len(chunks) == 1:
                        ## Short page/video: summarize in 1 fast call
                        final_summary = safe_invoke(llm, prompt.format(text=chunks[0].page_content))
                    else:
                        ## Long page/video: summarize each chunk safely with progress indicator
                        progress = st.progress(0, text="Processing long content in chunks...")
                        chunk_summaries = []
                        for i, chunk in enumerate(chunks):
                            part = safe_invoke(
                                llm,
                                f"Summarize the key points of this section in 100 words:\n\n{chunk.page_content}"
                            )
                            chunk_summaries.append(part)
                            progress.progress((i + 1) / len(chunks), text=f"Processed part {i + 1} of {len(chunks)}")
                            if i < len(chunks) - 1:
                                time.sleep(22)  # Keeps usage under 8,000 tokens/min
                        progress.empty()

                        ## Combine partial summaries into final 300-word summary
                        combined = "\n\n".join(chunk_summaries)
                        final_summary = safe_invoke(llm, prompt.format(text=combined))

                    st.success(final_summary)
        except Exception as e:
            st.exception(f"Exception: {e}")
