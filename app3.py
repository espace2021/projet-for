import os
from dotenv import load_dotenv

# LangChain - chargement & indexation
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# LangChain - outils & agent (nouvelle API v1)
from langchain_core.tools import tool
from langchain.agents import create_agent

# Google Gemini
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)

# ====================== 1. CHARGEMENT & INDEXATION DU CV ======================
loader = PyPDFLoader("Hassan_HachichaCV.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

# ====================== 2. LLM GOOGLE GEMINI ======================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=1000,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# ====================== 3. OUTILS ======================
# Avec create_agent, les outils peuvent rester "bruts" : c'est le modèle qui
# raisonne (Thought) sur le résultat brut renvoyé par l'outil, au lieu de
# faire un appel LLM supplémentaire à l'intérieur de chaque @tool.
# Ça colle mieux au principe ReAct (Thought -> Action -> Observation -> Thought...)
# et ça évite des appels LLM imbriqués inutiles.

@tool
def rechercher_dans_cv(query: str) -> str:
    """Recherche et extrait les passages du CV les plus pertinents pour une requête donnée.
    Utilise cet outil en premier pour localiser l'information avant de répondre."""
    docs_found = retriever.invoke(query)
    if not docs_found:
        return "Aucune information trouvée pour cette requête."
    return "\n\n---\n\n".join(doc.page_content for doc in docs_found)


@tool
def extraire_experiences(contexte: str) -> str:
    """Extrait et structure chronologiquement les expériences professionnelles
    à partir d'un texte déjà récupéré (poste, entreprise, période, missions)."""
    prompt = f"""À partir du texte suivant, extrait de façon claire et chronologique
les expériences professionnelles :
- Poste
- Entreprise / Institution
- Période
- Missions principales

Texte : {contexte}"""
    return llm.invoke(prompt).content


@tool
def analyser_competences(contexte: str) -> str:
    """Liste et organise les compétences techniques, soft skills et certifications
    à partir d'un texte déjà récupéré."""
    prompt = f"""Analyse le texte suivant et liste de façon organisée :
- Compétences techniques (langages, frameworks, outils)
- Certifications importantes
- Soft skills (si mentionnées)

Texte : {contexte}"""
    return llm.invoke(prompt).content


tools = [rechercher_dans_cv, extraire_experiences, analyser_competences]

# ====================== 4. PROMPT SYSTÈME (style ReAct) ======================
# create_agent implémente nativement la boucle ReAct (raisonnement -> appel
# d'outil -> observation -> nouveau raisonnement) via LangGraph. On n'a donc
# plus besoin d'un template "Thought/Action/Action Input/Observation" écrit
# à la main : le system_prompt sert seulement à orienter le comportement.
SYSTEM_PROMPT = """Tu es un expert en recrutement et analyse de CV.

Tu raisonnes selon le principe ReAct : à chaque étape, tu réfléchis (Thought)
à ce qu'il te manque pour répondre, tu choisis une action (Action = appel
d'outil) si nécessaire, tu observes le résultat (Observation), puis tu
recommences jusqu'à pouvoir donner une réponse finale complète.

**Instructions obligatoires :**
- Commence toujours par utiliser l'outil `rechercher_dans_cv` pour localiser
  les informations pertinentes dans le CV.
- Utilise `extraire_experiences` si la question porte sur le parcours
  professionnel, en lui passant le texte déjà trouvé par `rechercher_dans_cv`.
- Utilise `analyser_competences` si la question porte sur les compétences,
  certifications ou soft skills, en lui passant le texte déjà trouvé.
- Ne réponds qu'une fois que tu as assez d'observations pour être précis.
- Réponds en français, de façon claire, structurée et professionnelle.
- Ne dis jamais que tu as besoin du CV : il est déjà chargé et indexé.
"""

# ====================== 5. AGENT (create_agent, ReAct natif) ======================
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
)

# ====================== 6. TESTS ======================
if __name__ == "__main__":
    print("📄 Agent RAG CV - Hassan Hachicha (Gemini, create_agent / ReAct) - Prêt\n")

    questions = [
        "Quels sont les informations personnelles de Hassan Hachicha ?",
        "Quelles sont ses certifications les plus importantes ?",
        "Est-ce qu'il a déjà occupé un poste de directeur ?",
        "Résume son CV en 5 points clés.",
        "Quelles sont ses compétences en programmation, frameworks et bases de données ?",
    ]

    for q in questions:
        print(f"\n❓ Question : {q}")
        result = agent.invoke({"messages": [{"role": "user", "content": q}]})

        # ---- Trace ReAct complète (Thought -> Action -> Observation -> ...) ----
        print("\n🔎 Trace du raisonnement ReAct :")
        for msg in result["messages"]:
            msg_type = msg.__class__.__name__

            if msg_type == "HumanMessage":
                continue  # déjà affiché via "❓ Question"

            elif msg_type == "AIMessage" and getattr(msg, "tool_calls", None):
                # Le LLM a décidé d'agir : c'est l'étape Action
                for call in msg.tool_calls:
                    print(f"  🧠 Thought -> décide d'appeler l'outil : {call['name']}")
                    print(f"  ⚙️  Action  -> {call['name']}({call['args']})")

            elif msg_type == "ToolMessage":
                # Résultat brut de l'outil : c'est l'étape Observation
                contenu = msg.content
                apercu = contenu[:300] + ("..." if len(contenu) > 300 else "")
                print(f"  👁️  Observation ({msg.name}) -> {apercu}")

            elif msg_type == "AIMessage" and not getattr(msg, "tool_calls", None):
                # Pas d'appel d'outil = réponse finale
                print(f"  ✅ Thought final -> réponse prête\n")

        # ---- Réponse finale ----
        reponse = result["messages"][-1].content
        print("💬 Réponse finale :")
        print(reponse)
        print("-" * 90)