import os
from dotenv import load_dotenv
# LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
# OpenRouter
from langchain_openai import ChatOpenAI
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

load_dotenv(override=True)
# ====================== 1. CHARGEMENT & INDEXATION DU CV ======================
loader = PyPDFLoader("Sandra_Hammami_CV.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
chunks = splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

# ====================== 2. LLM (doit être défini AVANT les tools) ======================
llm = ChatOpenAI(
model="openai/gpt-oss-120b:free",
temperature=0,
max_tokens=1000,
api_key=os.getenv("OPENROUTER_API_KEY"),
base_url="https://openrouter.ai/api/v1",
extra_headers={"HTTP-Referer": "http://localhost", "X-Title": "CV Analyzer"},
)

# ====================== 3. OUTILS (sémantiquement améliorés) ======================
@tool
def rechercher_dans_cv(query: str) -> str:
    """Recherche et extrait de façon précise et ciblée les informations demandées dans le CV."""
    docs_found = retriever.invoke(query)
    if not docs_found:
        return "Aucune information trouvée pour cette requête."
    context = "\n\n".join([doc.page_content for doc in docs_found])
    prompt = f"""Requête de l'utilisateur : "{query}"
    Voici les extraits pertinents du CV de Sandra Hammami :
    {context}
    Réponds de façon claire, concise et directe à la requête.
    Ne garde que les informations utiles. Utilise des puces ou un tableau si c'est plus
    lisible."""
    # Ici on utilise le LLM pour filtrer et résumer
    return llm.invoke(prompt).content

@tool
def extraire_experiences(contexte: str) -> str:
    """Extrait et structure chronologiquement les expériences professionnelles."""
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
    """Liste et organise les compétences techniques, soft skills et
    certifications."""
    prompt = f"""Analyse le texte suivant et liste de façon organisée :
    - Compétences techniques (langages, frameworks, outils)
    - Certifications importantes
    - Soft skills (si mentionnées)
    Texte : {contexte}"""
    return llm.invoke(prompt).content

tools = [rechercher_dans_cv, extraire_experiences, analyser_competences]

# ====================== 4. PROMPT SYSTÈME (renforcé) ======================
prompt = ChatPromptTemplate.from_messages([
("system", """Tu es un expert en recrutement et analyse de CV.
**Instructions obligatoires :**
- Commence toujours par utiliser l'outil `rechercher_dans_cv` pour localiser les
informations.
- Utilise `extraire_experiences` pour le parcours professionnel.
- Utilise `analyser_competences` pour les compétences, certifications et skills.
- Réponds en français, de façon claire, structurée et professionnelle.
- Ne dis jamais que tu as besoin du CV : il est déjà chargé et indexé.
- dit moi quel tools tu as utilisé pour répondre a chaque question
"""),
("human", "{input}"),
("placeholder", "{agent_scratchpad}"),
])

# ====================== 5. AGENT ======================
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
agent=agent,
tools=tools,
verbose=False,
handle_parsing_errors=True,
max_iterations=12
)

# ====================== 6. TESTS ======================

if __name__ == "__main__":
    print("📄 Agent RAG CV - Sandra Hammami - Prêt\n")
    questions = [
    "Quels sont les informations personnelles de Sandra Hammami ?",
    "Quelles sont ses certifications les plus importantes ?",
    "Est-ce qu'il a déjà occupé un poste de directeur ?",
    "Résume son CV en 5 points clés.",
    "Quelles sont ses compétences en programmation, frameworks et bases de données ?"
    ]
    for q in questions:
        print(f"\n❓ Question : {q}")
        response = agent_executor.invoke({"input": q})
        print(response["output"])
        print("-" * 90)

  