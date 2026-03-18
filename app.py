import streamlit as st
from rag_chain import build_rag_chain

st.set_page_config(page_title="Financial Risk Analyst AI", layout="wide")
st.title("🏦 Financial Risk RAG")

# Initialize chain and vectorstore
if "qa_chain" not in st.session_state:
    with st.spinner("Loading AI Models..."):
        chain, vstore = build_rag_chain()
        st.session_state.qa_chain = chain
        st.session_state.vectorstore = vstore

question = st.text_input("Ask a question about the financial documents:")

if question:
    with st.spinner("Analyzing documents..."):
        # 1. Get the generated answer
        response = st.session_state.qa_chain.invoke(question)
        
        # 2. Get raw chunks with scores for the UI
        # We use similarity_search_with_score to get the 'Distance'
        docs_with_scores = st.session_state.vectorstore.similarity_search_with_score(question, k=2)

        # DISPLAY AREA
        st.subheader("🤖 AI Analysis")
        if response.strip():
            st.success(response)
        else:
            st.warning("The model couldn't find a specific answer. Try rephrasing.")

        st.divider()

        # SIDEBAR or BOTTOM SECTION for Sources
        st.subheader("🔍 Evidence & Confidence Scores")
        
        for i, (doc, score) in enumerate(docs_with_scores):
            # Calculate a readable confidence %
            # Score is usually L2 distance (lower is better)
            confidence = round(100 / (1 + score), 1)
            
            with st.expander(f"Source Chunk {i+1} — Confidence: {confidence}%"):
                st.write(f"**Text:** {doc.page_content}")
                st.caption(f"Metadata: {doc.metadata}")