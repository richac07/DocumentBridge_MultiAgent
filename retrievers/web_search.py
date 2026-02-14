#from langchain.chains import RetrievalQA
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import MongoDBAtlasVectorSearch
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from pymongo import MongoClient
from dotenv import load_dotenv
from langchain import hub
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
embeddings= HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

loader = WebBaseLoader("https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/")
docs = loader.load()
documents = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
).split_documents(docs)
vector = Chroma.from_documents(documents, embeddings)
retriever = vector.as_retriever()

# pull rag prompt
prompt = hub.pull("rlm/rag-prompt")

# Construct a chain to answer questions on your data
web_search_chain =(
    {"context": retriever, "question": RunnablePassthrough() }
    | prompt
    | model
    | StrOutputParser()
)
