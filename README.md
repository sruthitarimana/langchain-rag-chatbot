# 📄 PDF Knowledge Assistant using LangChain, Groq & FAISS

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDF documents and ask questions based on their content.

The application extracts text from PDFs, converts it into embeddings, stores them in a FAISS vector database, and uses Groq's Llama model to generate accurate answers from the uploaded documents.

---

## 🚀 Features

✅ Upload Multiple PDF Files

✅ Build Knowledge Base from PDFs

✅ Semantic Search using FAISS

✅ HuggingFace Embeddings

✅ Groq Llama 3.1 Integration

✅ Conversational Chat Interface

✅ Source Context Display

✅ Streamlit Web Application

---

## 🛠️ Tech Stack

### Frontend

* Streamlit

### LLM

* Groq
* Llama 3.1 8B Instant

### Framework

* LangChain

### Vector Database

* FAISS

### Embedding Model

* sentence-transformers/all-MiniLM-L6-v2

### PDF Processing

* PyPDF2

---

## 📂 Project Structure

```text
langchain-rag-chatbot/
│
├── app1.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
│
├── data/
│
└── faiss_index/
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/sruthitarimana/langchain-rag-chatbot.git

cd langchain-rag-chatbot
```

### Create Virtual Environment

```bash
py -3.11 -m venv venv
```

### Activate Virtual Environment

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a file named `.env`

```text
GROQ_API_KEY=your_groq_api_key
```

---

## ▶️ Run Application

```bash
streamlit run app1.py
```

---

## 🧠 How It Works

### Step 1: Upload PDF

User uploads one or more PDF files.

### Step 2: Text Extraction

PyPDF2 extracts text from the uploaded PDFs.

### Step 3: Chunking

Large text is split into smaller chunks using LangChain's RecursiveCharacterTextSplitter.

### Step 4: Embeddings

Text chunks are converted into vector embeddings using HuggingFace Embeddings.

### Step 5: Vector Storage

Embeddings are stored inside a FAISS Vector Database.

### Step 6: User Query

User asks a question related to the uploaded PDFs.

### Step 7: Retrieval

FAISS retrieves the most relevant chunks.

### Step 8: Answer Generation

Groq Llama 3.1 generates an answer using only the retrieved context.

---

## 🔄 RAG Architecture

```text
PDF Upload
     │
     ▼
Text Extraction
     │
     ▼
Chunking
     │
     ▼
Embeddings
     │
     ▼
FAISS Vector Store
     │
     ▼
Retriever
     │
     ▼
Groq LLM
     │
     ▼
Generated Answer
```

---

## 🎯 Learning Outcomes

* Retrieval-Augmented Generation (RAG)
* LangChain Fundamentals
* Vector Databases (FAISS)
* Embeddings
* Prompt Engineering
* Groq API Integration
* Streamlit Application Development

---

## 📸 Demo

Upload your PDFs and ask questions such as:

* "What is Machine Learning?"
* "Summarize Chapter 2"
* "What are the key findings in this document?"

The assistant answers only from the uploaded documents.

---

## 👩‍💻 Author

**Sruthi Tarimana**

GitHub:
https://github.com/sruthitarimana

---

⭐ If you found this project useful, consider giving it a star.
