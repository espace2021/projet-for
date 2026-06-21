from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool
from dotenv import load_dotenv


def main():
    load_dotenv(override=True)
    # =========================================================
    # 1. LOAD CSV
    # =========================================================
    loader = CSVLoader(
        file_path="products.csv",
        encoding="utf-8",
    )
    docs = loader.load()

    print("Lignes chargées :", len(docs))
    print("Extrait :", docs[0].page_content[:200])

    # =========================================================
    # 2. CHUNKING
    # =========================================================
    # Pour un CSV, chaque ligne est déjà un "document" cohérent
    # (ex: "product_id: 1\nproduct_name: Chocolate Sandwich Cookies\n...").
    # On garde quand même un splitter au cas où certaines lignes seraient longues.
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
        model="gemini-2.5-flash",  # (Gemini 2.5 Flash API)
        temperature=0
    )

    # =========================================================
    # 6. RETRIEVER -> TOOL (le coeur du pattern ReAct)
    # =========================================================
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    # ------
    # Tool 1
    # ------
    @tool
    def search_products(query: str) -> str:
        """Recherche des informations sur des produits (nom, prix, rayon,
        département) dans la base de données produits à partir d'une requête
        en langage naturel. Utilise cet outil chaque fois que tu as besoin
        d'informations factuelles issues du catalogue produits pour répondre
        à la question de l'utilisateur."""
        docs_found = retriever.invoke(query)
        if not docs_found:
            return "Aucun résultat trouvé pour cette requête."
        return "\n\n".join(d.page_content for d in docs_found)

    # ------
    # Tool 2
    # ------
    @tool
    def calculate_price(expression: str) -> str:
        """Effectue un calcul mathématique sur des prix (addition, soustraction,
        multiplication, division, moyenne, etc.). Utilise cet outil chaque fois
        qu'un calcul numérique est nécessaire — ne calcule JAMAIS de tête.
        Exemple d'entrée : '12.56 * 3' ou '(12.56 + 28.86 + 25.67) / 3'."""
        import re
        try:
            result = eval(expression)  
            return f"Résultat : {round(result, 2)}"
        except Exception as e:
            return f"Erreur de calcul : {e}"
    
    tools = [search_products, calculate_price]

    # =========================================================
    # 7. AGENT REACT (create_agent remplace AgentExecutor)
    # =========================================================
    # create_agent construit un graphe (via LangGraph en interne) qui
    # implémente nativement la boucle ReAct :
    #   Thought (raisonnement du LLM)
    #   -> Action (appel de tool si besoin, ex: search_products)
    #   -> Observation (résultat du tool réinjecté dans les messages)
    #   -> ... répété jusqu'à ce que le LLM réponde sans appeler de tool.
    system_prompt = """Tu es un agent intelligent de recherche produits.
Tu as accès à deux outils :
- search_products : pour chercher des informations dans le catalogue (nom, rayon, département, prix)
- calculate_price : pour TOUT calcul numérique sur des prix (somme, moyenne, multiplication...)

Règles de raisonnement (style ReAct) :
1. Si la question nécessite un calcul, récupère d'abord les prix nécessaires
   via search_products, PUIS utilise calculate_price pour le calcul exact.
2. Ne fais jamais de calcul mental approximatif — utilise toujours calculate_price.
3. Réponds toujours en français, de façon claire et concise.
"""

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    # =========================================================
    # 8. QUERY
    # =========================================================
    query = "Combien coûteraient 2 Milk Chocolate Toffee et 1 sachet de thé oolong ?"

    result = agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )

    # Le résultat contient l'historique complet des messages
    # (Thought/Action/Observation inclus). Le dernier message
    # est la réponse finale de l'agent.
    final_message = result["messages"][-1]

    print("\n=== TRACE COMPLÈTE (style ReAct) ===")
    for m in result["messages"]:
        role = getattr(m, "type", m.__class__.__name__)
        content = getattr(m, "content", "")
        tool_calls = getattr(m, "tool_calls", None)
        if tool_calls:
            print(f"[{role}] Action -> {tool_calls}")
        elif content:
            print(f"[{role}] {content[:300]}")

    print("\n=== RÉPONSE FINALE ===")
    print(final_message.content)


if __name__ == "__main__":
    main()