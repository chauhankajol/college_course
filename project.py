
import os
from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# =====================================================
# 1. ENVIRONMENT CONFIGURATION
# =====================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")


# =====================================================
# 2. INITIALIZE EMBEDDINGS
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# =====================================================
# 3. PDF RETRIEVER
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def build_retriever(pdf_filename):

    pdf_path = os.path.join(BASE_DIR, pdf_filename)

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    if not documents:
        raise ValueError(
            f"No content found in {pdf_filename}"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(
            f"No chunks generated from {pdf_filename}"
        )

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_store.as_retriever(
        search_kwargs={"k": 4}
    )


# =====================================================
# 4. BUILD RETRIEVERS
# =====================================================

academic_retriever = build_retriever(
    "academics_handbook.pdf"
)

fee_retriever = build_retriever(
    "fee_structure.pdf"
)


# =====================================================
# 5. GROQ LLM
# =====================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.4,
    api_key=GROQ_API_KEY
)


# =====================================================
# 6. LANGGRAPH STATE
# =====================================================

class State(TypedDict):

    programme: str

    messages: Annotated[list, add_messages]

    query_type: str

    retrieved_context: str


# =====================================================
# 7. CLASSIFIER NODE
# =====================================================

def classifier_node(state: State):

    last_message = state["messages"][-1].content

    prompt = f"""
You are a college query classifier.

Classify the student's query into exactly one category:

1. academic:
Exams, attendance, grading, credits, course structure,
promotion and degree requirements.

2. fee:
Tuition fees, payments, refunds, scholarships,
late charges and financial matters.

3. general:
Greetings, casual conversation and general questions.

Student query:
{last_message}

Return ONLY one word:
academic, fee, or general.
"""

    response = llm.invoke(prompt)

    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"

    elif "fee" in category:
        category = "fee"

    else:
        category = "general"

    return {
        "query_type": category
    }


# =====================================================
# 8. ACADEMIC NODE
# =====================================================

def academic_node(state: State):

    query = state["messages"][-1].content

    docs = academic_retriever.invoke(query)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    return {
        "retrieved_context": context
    }


# =====================================================
# 9. FEE NODE
# =====================================================

def fee_node(state: State):

    query = state["messages"][-1].content

    docs = fee_retriever.invoke(query)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    return {
        "retrieved_context": context
    }


# =====================================================
# 10. GENERAL NODE
# =====================================================

def general_node(state: State):

    return {
        "retrieved_context": "no_retrieval_needed"
    }


# =====================================================
# 11. RESPONSE NODE
# =====================================================

def response_node(state: State):

    query = state["messages"][-1].content

    programme = state.get(
        "programme",
        "Unknown"
    )

    context = state["retrieved_context"]

    if context == "no_retrieval_needed":

        prompt = f"""
You are a friendly college AI assistant.

You are talking to a {programme} student.

Answer the following general question politely.

Question:
{query}
"""

    else:

        prompt = f"""
You are an intelligent college AI assistant.

Student Programme: {programme}

Use ONLY the official college document context below
to answer the student's academic or fee question.

Retrieved Context:
{context}

Student Question:
{query}

Instructions:
1. Give a clear and friendly answer.
2. Use only the retrieved document information.
3. Prioritize programme-specific information.
4. Never invent fees, rules or academic information.
5. If information is unavailable, clearly say that
   the official documents do not contain the answer.
"""

    response = llm.invoke(prompt)

    return {
        "messages": [
            {
                "role": "assistant",
                "content": response.content.strip()
            }
        ]
    }


# =====================================================
# 12. CONDITIONAL ROUTER
# =====================================================

def router_query(state: State):

    query_type = state["query_type"]

    if query_type == "academic":
        return "academic_node"

    elif query_type == "fee":
        return "fee_node"

    return "general_node"


# =====================================================
# 13. BUILD LANGGRAPH
# =====================================================

graph = StateGraph(State)

graph.add_node("classifier", classifier_node)

graph.add_node("academic_node", academic_node)

graph.add_node("fee_node", fee_node)

graph.add_node("general_node", general_node)

graph.add_node("response_node", response_node)


graph.add_edge(START, "classifier")


graph.add_conditional_edges(
    "classifier",
    router_query
)


graph.add_edge(
    "academic_node",
    "response_node"
)

graph.add_edge(
    "fee_node",
    "response_node"
)

graph.add_edge(
    "general_node",
    "response_node"
)


graph.add_edge(
    "response_node",
    END
)


# =====================================================
# 14. COMPILE APPLICATION
# =====================================================

app = graph.compile()

print("College AI Assistant Graph Compiled Successfully!")
