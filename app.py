
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="College AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. IMPORT BACKEND
# =====================================================

try:
    from project import app as college_graph

except Exception as e:
    st.error("Backend initialization failed!")
    st.exception(e)
    st.stop()


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #ffffff;
}

.block-container {
    max-width: 1000px;
    padding-top: 2rem;
}

.main-title {
    font-size: 35px;
    font-weight: 700;
    color: white;
    text-align: center;
}

.subtitle {
    color: #FFFFFF;
    text-align: center;
    font-size: 15px;
    margin-bottom: 30px;
}

.sidebar-title {
    font-size: 22px;
    font-weight: bold;
    color: white;
}

.footer {
    text-align: center;
    color: #ffffff;
    font-size: 12px;
    padding-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. SESSION STATE
# =====================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "graph_messages" not in st.session_state:
    st.session_state.graph_messages = []

if "programme" not in st.session_state:
    st.session_state.programme = "BCA"

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None


# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-title">🎓 College AI</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Student Profile")

    programmes = ["BCA", "BBA", "B.Com (H)"]

    st.session_state.programme = st.selectbox(
        "Select your programme",
        programmes,
        index=programmes.index(
            st.session_state.programme
        )
    )

    st.success(
        f"Programme: {st.session_state.programme}"
    )

    st.divider()

    st.subheader("What can I help with?")

    st.markdown("""
    📚 **Academic Questions**

    - Exams and attendance
    - Course structure
    - Grading and credits
    - Degree requirements

    💰 **Fee Questions**

    - Tuition fees
    - Payment information
    - Refunds
    - Scholarships

    💬 **General Questions**

    - College-related queries
    - General conversation
    """)

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.chat_history = []
        st.session_state.graph_messages = []
        st.session_state.pending_query = None

        st.rerun()

    st.caption("Powered by LangGraph + Groq + FAISS")


# =====================================================
# 6. MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    '🎓 College AI Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your personal AI assistant for academic, fee '
    'and college queries.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 7. WELCOME SCREEN
# =====================================================

if not st.session_state.chat_history:

    st.markdown("### 👋 Welcome!")

    st.write(
        f"Hello! You are using the assistant as a "
        f"**{st.session_state.programme}** student."
    )

    st.write("Ask me anything about your college.")

    st.markdown("### Try asking:")

    suggestions = [
        "What is the minimum attendance required?",
        "What is the BCA tuition fee?",
        "Explain the examination process.",
        "What are the scholarship options?"
    ]

    cols = st.columns(2)

    for i, question in enumerate(suggestions):

        with cols[i % 2]:

            if st.button(
                question,
                use_container_width=True,
                key=f"suggestion_{i}"
            ):

                st.session_state.pending_query = question

                st.rerun()


# =====================================================
# 8. DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("category")
        ):

            st.caption(
                f"Query category: "
                f"{message['category'].title()}"
            )


# =====================================================
# 9. CHAT INPUT
# =====================================================

user_query = st.chat_input(
    "Ask your college-related question..."
)


# Handle suggestion buttons

if st.session_state.pending_query:

    user_query = st.session_state.pending_query

    st.session_state.pending_query = None


# =====================================================
# 10. LANGGRAPH EXECUTION
# =====================================================

if user_query:

    # Save user message

    st.session_state.chat_history.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    try:

        with st.chat_message("assistant"):

            with st.spinner(
                "🤖 College AI is thinking..."
            ):

                # Invoke LangGraph

                result = college_graph.invoke({

                    "programme": st.session_state.programme,

                    "messages": (
                        st.session_state.graph_messages
                        + [
                            {
                                "role": "human",
                                "content": user_query
                            }
                        ]
                    )

                })

                # Extract final answer

                answer = result["messages"][-1].content

                # Update graph history

                st.session_state.graph_messages = (
                    result["messages"]
                )

                # Extract category

                category = result.get(
                    "query_type",
                    "general"
                )

                # Display answer

                st.markdown(answer)

                st.caption(
                    f"Query category: {category.title()}"
                )

        # Save assistant response

        st.session_state.chat_history.append({

            "role": "assistant",

            "content": answer,

            "category": category

        })

    except Exception as e:

        st.error("Something went wrong!")

        st.exception(e)

        # Remove failed user message

        st.session_state.chat_history.pop()

    # Refresh UI

    st.rerun()


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.markdown(
    '<div class="footer">'
    'College AI Assistant | Built with LangGraph, '
    'Groq, FAISS and Streamlit'
    '</div>',
    unsafe_allow_html=True
)
