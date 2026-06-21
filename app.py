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
    loader = PyPDFLoader("Journal0422026.pdf")
    docs = loader.load()
    print("Pages chargées :", len(docs))
    print("Extrait :", docs[0].page_content[:200])
    # =========================================================
    # 2. CHUNKING
    # =========================================================
    splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=200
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
    print("Index FAISS créé ")
    # =========================================================
    # 5. GEMINI LLM
    # =========================================================
    llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", # (Gemini 2.5 Flash API)
    temperature=0
    )
    # =========================================================
    # 5. RETRIEVER (RAG CORE)
    # =========================================================
    retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}
    )
    # =========================================================
    # 6. AGENT LOOP (Recherche Augmentée et Réflexive)
    # =========================================================
    def agentic_rag(query, max_steps=3):
        current_query = query
        for step in range(max_steps):
            print(f"\n Étape {step+1} - Requête : {current_query}")
            # --- 1. AUGMENTATION (Retrieval) ---
            docs_found = retriever.invoke(current_query)
            context = "\n\n".join([d.page_content for d in docs_found])
            print(f"Contexte récupéré (extrait) : {context[:300]}...\n")
            # --- 2. RÉFLEXION (Prompt de décision) ---
            prompt = f"""
            Tu es un assistant juridique expert en analyse du Journal Officiel.
            CONTEXTE RÉCUPÉRÉ (Décrets et nominations) :
            CONTEXTE RÉCUPÉRÉ:
            {context}
            QUESTION ORIGINALE:
            {query}
            QUESTION ACTUELLE:
            {current_query}
            Règles de décision (Postures Réflexives):
            1. Si le contexte est suffisant pour répondre précisément à la question

            originale, réponds en commençant par "FINAL:".

            2. Si le contexte est incomplet, hors-sujet ou trop vague, propose une
            meilleure requête de recherche pour compléter tes informations en commençant par
            "REWRITE:".

            Réponds en français.
            """
            response = llm.invoke(prompt)
            text = response.content
            #print(f"LLM a décidé : {text[:100]}...") # Log partiel pour lisibilité
            print(f"--- DÉCISION BRUTE DU LLM ---\n{text}\n----------------------------")

            # --- 3. LOGIQUE DE L'AGENT (Contrôle du flux) ---
            if "REWRITE:" in text:
            # L'agent a réfléchi et a décidé que la recherche était insuffisante
                current_query = text.split("REWRITE:")[1].strip()
                continue 
                # On recommence la boucle avec la nouvelle requête
            elif "FINAL:" in text:
                # L'agent a validé l'information, on sort de la boucle immédiatement
                return text.split("FINAL:")[1].strip()
            else:
                # Sécurité si le LLM ne respecte pas strictement le format
                return text
        return "Échec : L'agent n'a pas pu générer de réponse finale après le nombre d'étapes maximum."
    # =========================================================
    # 7. QUERY
    # =========================================================
    query = "arreté du ministre de l'enseignement supérieur ?"
    response = agentic_rag(query)
    print("\n=== RÉPONSE LLM ===")
    print(response)

if __name__ == "__main__":
    main()  