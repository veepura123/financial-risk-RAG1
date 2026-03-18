import os
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def build_rag_chain():
    # 1. Model & Tokenizer (Using Text2Text for T5 stability)
    model_id = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=100,
        return_full_text=False,
        model_kwargs={"temperature": 0.1, "do_sample": True}
    )
    llm = HuggingFacePipeline(pipeline=pipe)

    # 2. Vectorstore
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    
    # 3. Strict Prompt (T5 works best with short, direct prompts)
    template = """Answer the question based strictly on the context below.
Context: {context}
Question: {question}
Answer:"""
    prompt = PromptTemplate.from_template(template)

    # 4. The Chain
    # Note: we use k=2 to avoid hitting the T5 token limit
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, vectorstore