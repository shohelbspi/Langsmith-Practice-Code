from langchain_groq import ChatGroq

from langchain_ollama import OllamaEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda

from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

from langsmith import traceable

import os

os.environ['LANGCHAIN_PROJECT'] = "Rag Chatbot"

load_dotenv()

pdf_path = 'islr.pdf'

@traceable(name='load_pdf')
def load_pdf(path:str):
    loader = PyPDFLoader(path)
    return loader.load()

@traceable(name='split_documents')
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)

@traceable(name='build_vectorstore')
def build_vectorstore(splits):
    emb = OllamaEmbeddings(model='nomic-embed-text:v1.5')
    vs = FAISS.from_documents(splits,emb)

    return vs

@traceable(name='setup_pipeline')
def setup_pipeline(path:str):
    docs = load_pdf(path)
    split = split_documents(docs)
    vs = build_vectorstore(split)

    return vs

llm = ChatGroq(model='moonshotai/kimi-k2-instruct-0905')

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

vs = setup_pipeline(pdf_path)
retriver = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})

parallel = RunnableParallel({
    "context": retriver | RunnableLambda(format_docs),
    "question": RunnablePassthrough(),
})

chain = parallel | prompt | llm | StrOutputParser()

# ---------- run a query (also traced) ----------
print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
q = input("\nQ: ").strip()

# Give the visible run name + tags/metadata so it’s easy to find:
config = {
    "run_name": "pdf_rag_query"
}

ans = chain.invoke(q, config=config)
print("\nA:", ans)
