from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#Mismo modelo que en feed
embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#Nombre de la coleccion donde va a extraer la informacion
collectionName = "quijote"

#Revisar base de datos
db = Chroma(
    collection_name=collectionName,
    embedding_function=embeddings_model,
    persist_directory="./chroma_db"
)

query = "Que paso con los molinos de viento?"

found_fragments = db.similarity_search(query, k=10)

for i, document in enumerate(found_fragments):
    page_number = document.metadata.get("page", "Desconocida")
    print(document.page_content)
