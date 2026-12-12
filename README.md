# 🎓 College AI Assistant – RAG-Based Intelligent Chatbot

An AI-powered College Assistant built using **Python, LangGraph, RAG (Retrieval-Augmented Generation), FAISS, and Groq LLM**. It helps BCA, BBA, and B.Com (H) students get quick and accurate answers to their academic, fee-related, and general college queries using college PDF documents.

## 🚀 Project Overview

The College AI Assistant uses a document-based RAG pipeline to retrieve relevant information from college documents and generate context-aware responses using an LLM.

Instead of manually searching through lengthy PDF documents, students can simply ask questions and receive relevant answers through an interactive chatbot interface.

## ✨ Key Features

- **AI-Powered Chatbot:** Answers student queries using an LLM.
- **RAG Implementation:** Retrieves relevant information from college PDF documents.
- **LangGraph Workflow:** Manages the chatbot workflow and query processing.
- **Query Classification:** Automatically classifies queries into Academic, Fee, and General categories.
- **PDF Document Retrieval:** Uses FAISS vector search to retrieve relevant document chunks.
- **Programme Selection:** Supports BCA, BBA, and B.Com (H) students.
- **Interactive Streamlit UI:** User-friendly chatbot interface.
- **Chat History:** Maintains conversation history during the session.
- **Context-Aware Responses:** Generates answers based on retrieved college information.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | Frontend / UI |
| LangGraph | Workflow orchestration |
| LangChain | LLM and RAG integration |
| Groq API | LLM inference |
| FAISS | Vector similarity search |
| HuggingFace | Text embeddings |
| PyPDF | PDF document loading |
| Sentence Transformers | Embedding model |

## 🏗️ Architecture

```text
             Student Query
                   |
                   v
          Streamlit Chat UI
                   |
                   v
             LangGraph
                   |
                   v
          Query Classification
                   |
          +--------+--------+
          |        |        |
       Academic   Fees    General
          |        |        |
          v        v        v
       PDF RAG   PDF RAG   LLM
          |        |        |
          +--------+--------+
                   |
                   v
            FAISS Retrieval
                   |
                   v
             Groq LLM
                   |
                   v
           Generated Response
                   |
                   v
             Streamlit UI
```

## 📂 Project Structure

```text
College-AI-Assistant/
│
├── app.py                  # Streamlit frontend
├── project.py              # LangGraph backend workflow
│
├── academics_handbook.pdf  # Academic information
├── fee_structure.pdf       # College fee information
│
├── requirements.txt        # Project dependencies
├── .env                    # API credentials (not committed)
├── .gitignore              # Ignored files
│
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd College-AI-Assistant
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

## 🔄 How It Works

1. The student enters a question through the Streamlit interface.
2. LangGraph processes the query through the workflow.
3. A classification step identifies the query category.
4. For academic and fee queries, the RAG pipeline retrieves relevant information from college PDF documents.
5. FAISS performs similarity search to find relevant document chunks.
6. The retrieved context is passed to the Groq-powered LLM.
7. The LLM generates a response and displays it in the chatbot interface.

## 🎯 Use Cases

- Finding academic information.
- Understanding college fee structures.
- Getting answers to common college-related questions.
- Reducing manual searching through college documents.
- Providing students with an interactive information assistant.

## 🔮 Future Improvements

- Add more college documents and knowledge sources.
- Implement hybrid search for better retrieval accuracy.
- Add source citations to generated answers.
- Deploy the application on a cloud platform.
- Add authentication and student-specific features.

## 👩‍💻 Author

**Kajol Chauhan**

Software Developer | MERN Stack | Generative AI | Python | LangChain | LangGraph

---

⭐ If you find this project useful, consider giving this repository a star!

**Built with Python, LangGraph, RAG, and Generative AI.**
