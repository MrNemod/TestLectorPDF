from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

#LazyLoad Carga el archivo desde el disco sin hacer uso de la memoria RAM para no saturarla
pdf = "documento_pruebas.pdf"
loader = PyPDFLoader(pdf)

#Separar el texto en chunks de 1000 caracteres
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

#Embedding para asignar un calificacion a cada bloque
embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#Crecar la base de datos vectorial ChromaDB en disco
db = Chroma(
    collection_name=pdf.replace(".pdf", ""),
    embedding_function=embeddings_model,
    persist_directory="./chroma_db"
)

#Obtener bases de datos existentes para no indexar nuevamente la misma informacion
db_list = db.get()
if not len(db_list['ids']) > 0:
    for page in loader.lazy_load():
        page_fragments = text_splitter.split_documents([page])
        #Si la pagina esta vacia no la manda a la BD
        if not page_fragments:
            continue
        db.add_documents(page_fragments)
