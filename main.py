from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
def main():
    load_dotenv(override=True)
# =========================================================
# 1. LOAD PDF
# =========================================================
    loader = PyPDFLoader("Guide des procédures RH.pdf")
    docs = loader.load()
    print("Pages chargées :", len(docs))
    print("Extrait :", docs[0].page_content[:200])
# =========================================================
# 2. CHUNKING
# =========================================================


    splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)
    print("Chunks :", len(chunks))
# =========================================================
# 3. EMBEDDINGS (MODERN WAY)
# =========================================================
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
# =========================================================
# 4. VECTOR STORE (FAISS via LangChain)
# =========================================================
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("Index FAISS créé ✔")
# =========================================================
# 5. GEMINI LLM
# =========================================================
    llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", # (Gemini 2.5 Flash API)
    temperature=0
    )
# =========================================================
# 6. RETRIEVER (RAG CORE)
# =========================================================
    retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
    )
# =========================================================
# 7. QUERY TEST
# =========================================================
    query = "Extrait la procédure complète de congés payés , étape par étape, avec les délais, les responsables et les documents à utiliser?"
    docs_found = retriever.invoke(query)
    # concaténer le contexte
    context = "\n\n".join([d.page_content for d in docs_found])



    # prompt simple RAG
    prompt = f"""
    Tu es un assistant qui répond uniquement avec le contexte.
    CONTEXTE:
    {context}
    QUESTION:
    {query}
    Réponds clairement en français.
    """
    response = llm.invoke(prompt)
    print("\n=== RÉPONSE LLM ===")
    print(response.content)

if __name__ == "__main__":
    main()