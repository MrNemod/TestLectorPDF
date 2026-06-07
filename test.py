from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#Mismo modelo que en feed
embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

#Nombre de la coleccion donde va a extraer la informacion
collectionName = "documento_pruebas"

#Revisar base de datos
db = Chroma(
    collection_name=collectionName,
    embedding_function=embeddings_model,
    persist_directory="./chroma_db"
)

#Modelo LLM local con Ollama
llm = ChatOllama(model="llama3", temperature=0)

#Estructura del prompt con las instrucciones y el contexto para el LLM
prompt = ChatPromptTemplate.from_messages([
    ("system",
            """
            Eres un asistente de preguntas y respuestas.
            
            Debes responder ÚNICAMENTE utilizando la información presente en el contexto proporcionado.
            
            Reglas:
            1. No uses conocimientos externos.
            2. No inventes hechos, nombres, eventos ni conclusiones.
            3. Si la respuesta no aparece explícitamente en el contexto, indica:
               "No encontré suficiente información en el contexto para responder esa pregunta."
            4. Si el contexto permite una respuesta parcial, responde únicamente con la información disponible y aclara qué información falta.
            5. No hagas suposiciones ni inferencias que no estén respaldadas por el contexto.
            6. Sé preciso y cita los hechos tal como aparecen en el contexto.
            7. Si el contexto contiene información contradictoria o insuficiente, indícalo.
            8. Si el contexto indica un numero de pagina mencionalo
            
            Contexto:
            {context}
            """),
    ("human", "{question}")
])

#Parseador para transformar la respuesta del LLM a texto plano
parser = StrOutputParser()

#Pipeline LCEL unificando el Prompt, el LLM y el Parser
chain = prompt | llm | parser

query = ("Durante un Error de Sincronía (Código: ERR_BLAZAR_920), el operador necesita estabilizar la Cámara de Conmutación Crono-estática de inmediato a través de la interfaz de comandos alternativa. ¿Puede el operador ejecutar este puente de datos utilizando accesos raíz (root) en el firmware para acelerar el proceso?")

#Búsqueda de los fragmentos más cercanos en la base de datos
found_fragments = db.similarity_search(query, k=5)

#Unir el contenido de todos los fragmentos en una sola cadena de texto
context = "\n\n".join([document.page_content for document in found_fragments])

#Ejecutar la cadena mandando el contexto del PDF y la pregunta
response = chain.invoke({"context": context, "question": query})

print(response)