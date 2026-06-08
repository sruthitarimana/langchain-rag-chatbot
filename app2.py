import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()

# --- LOGIC FUNCTIONS ---

def get_pdf_text(pdf_docs):
    """Extraction Phase: Reading the documents."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_vector_store(text_chunks):
    """Indexing Phase: Converting text to math."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_conversational_chain():
    """Retrieval Phase: Preparing the AI Response logic."""
    prompt_template = """
    Answer the question as detailed as possible from the provided context. If the answer is not in
    provided context, just say, "answer is not available in the context".\n\n
    Context:\n {context}?\n
    Question: \n{question}\n
    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)

def user_input(user_question):
    """The 'Brain' of the Chatbot: Retrieval + Generation."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Load the database created earlier
    new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    # Search for similar content
    docs = new_db.similarity_search(user_question)
    
    chain = get_conversational_chain()
    response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
    
    st.write("🤖 AI Assistant: ", response["output_text"])

# --- USER INTERFACE (STREAMLIT) ---

def main():
    # Page setup - critical to do this first
    st.set_page_config(page_title="AI Chatbot Classroom", page_icon="🎓")
    st.header("Chat with PDF using Gemini 💁")

    # Ask the user a question
    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        if os.path.exists("faiss_index"):
            user_input(user_question)
        else:
            st.error("Please process the PDF files in the sidebar first!")

    # Sidebar for controls
    with st.sidebar:
        st.title("Admin Menu:")
        pdf_docs = st.file_uploader("Upload Lesson PDFs", accept_multiple_files=True)
        
        if st.button("Submit & Process"):
            if pdf_docs:
                with st.spinner("Teaching the AI..."):
                    raw_text = get_pdf_text(pdf_docs)
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
                    chunks = text_splitter.split_text(raw_text)
                    get_vector_store(chunks)
                    st.success("The AI has successfully learned your documents!")
            else:
                st.error("Please upload at least one PDF.")

# --- THE START BUTTON ---
# This ensures the code actually runs when executed.
if __name__ == "__main__":
    main()