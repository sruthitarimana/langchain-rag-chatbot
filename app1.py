import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
#from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# ---------------------------------------------------
# Load Environment Variables
# ---------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found in .env file")
    st.stop()

# ---------------------------------------------------
# Configuration
# ---------------------------------------------------

MODEL_NAME = "llama-3.1-8b-instant"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = "faiss_index"

st.set_page_config(
    page_title="PDF Knowledge Assistant",
    page_icon="📄",
    layout="wide"
)

# ---------------------------------------------------
# Build Vector Database
# ---------------------------------------------------

def process_pdfs(pdf_docs):

    text = ""

    for pdf in pdf_docs:
        reader = PdfReader(pdf)

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    if not text.strip():
        st.error("No readable text found in uploaded PDFs.")
        return False

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )

    vector_store.save_local(DB_PATH)

    return True

# ---------------------------------------------------
# Load QA Chain
# ---------------------------------------------------

@st.cache_resource
def load_qa_chain():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    db = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    prompt_template = """
You are an intelligent PDF assistant.

Answer ONLY from the provided context.

If the answer cannot be found, reply:

"Answer is not available in the provided documents."

---------------------
Context:
{context}
---------------------

Question:
{question}

Answer:
"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=MODEL_NAME,
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=db.as_retriever(
            search_kwargs={"k": 4}
        ),
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": prompt
        }
    )

    return qa_chain

# ---------------------------------------------------
# Main App
# ---------------------------------------------------

def main():

    st.title("📄 PDF Knowledge Assistant")
    st.write("Upload one or more PDF files and ask questions about them.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ---------------- Sidebar ----------------

    with st.sidebar:

        st.header("📂 Document Manager")

        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )

        if st.button("Build Knowledge Base"):

            if uploaded_files:

                with st.spinner("Processing PDFs..."):

                    success = process_pdfs(
                        uploaded_files
                    )

                if success:
                    load_qa_chain.clear()
                    st.success(
                        "Knowledge Base Created Successfully!"
                    )

            else:
                st.warning(
                    "Please upload at least one PDF."
                )

    # ------------- Display Chat History -------------

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):
            st.markdown(
                message["content"]
            )

    # ---------------- Chat Input ----------------

    user_question = st.chat_input(
        "Ask a question about your PDFs..."
    )

    if user_question:

        if not os.path.exists(DB_PATH):
            st.error(
                "Please build the knowledge base first."
            )
            return

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                chain = load_qa_chain()

                response = chain.invoke(
                    {
                        "query": user_question
                    }
                )

                answer = response["result"]

                st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        with st.expander(
            "📖 View Retrieved Context"
        ):

            for i, doc in enumerate(
                response["source_documents"],
                start=1
            ):

                st.markdown(
                    f"### Chunk {i}"
                )

                st.write(
                    doc.page_content
                )

                st.divider()

# ---------------------------------------------------
# Run Application
# ---------------------------------------------------

if __name__ == "__main__":
    main()

