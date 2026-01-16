import streamlit as st
import fitz  # PyMuPDF
from huggingface_hub import InferenceClient

try:
    HF_TOKEN = st.secrets['HF_TOKEN']
except KeyError:
    st.error("HF_TOKEN not found in Streamlit secrets. Please add it to your `secrets.toml` file or Colab secrets.")
    st.stop()

if not HF_TOKEN:
    st.error("HF_TOKEN is empty. Please ensure it's correctly set in Streamlit secrets.")
    st.stop()

client = InferenceClient(model="meta-llama/Llama-3.1-8B-Instruct", token=HF_TOKEN)

@st.cache_data # Cache the extraction result for performance
def extract_text_from_pdf(pdf_file):
    """Extracts text from an uploaded PDF file."""
    try:
        pdf_bytes = pdf_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = ""
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text += page.get_text()
        doc.close()
        return text
    except Exception as e:
        st.error(f"Error processing PDF: {e}")
        return None

@st.cache_data(show_spinner=False) # Cache the summary and hide spinner as LLM has its own loading indicator
def summarize_text(text):
    """Summarizes the given text using the Llama-3.1-8B-Instruct model."""
    if not text:
        return "No text to summarize."

    # Craft an appropriate prompt for summarization using chat_completion format
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Please summarize the following text concisely and accurately. Provide a summary that captures the main points of the document in under 200 words."},
        {"role": "user", "content": text}
    ]

    try:
        with st.spinner("Generating summary using Llama 3.1..."):
            response = client.chat_completion(
                messages=messages,
                model="meta-llama/Llama-3.1-8B-Instruct",
                max_tokens=250 # Adjust as needed for desired summary length
            )
        return response.choices[0].message.content.strip()
    except Exception as e:
        st.error(f"Error during summarization: {e}")
        return "Failed to generate summary."

# 5. Streamlit Application Structure
st.set_page_config(page_title="PDF Summarizer", page_icon="📄")

st.title("📄 AI-Powered PDF Summarizer")
st.markdown("Upload a PDF document and get a concise summary using `meta-llama/Llama-3.1-8B-Instruct`.")

# File uploader widget
uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    with st.spinner("Extracting text from PDF..."):
        extracted_text = extract_text_from_pdf(uploaded_file)

    if extracted_text:
        st.success("Text extracted successfully!")
        with st.expander("View Extracted Text"):
            st.text_area("", extracted_text, height=300)

        if st.button("Summarize Document"):
            summary = summarize_text(extracted_text)

            if summary:
                st.subheader("Summary")
                st.info(summary)
            else:
                st.error("Could not generate summary. Please try again.")
    else:
        st.error("Could not extract text from the PDF. Please check the file.")
