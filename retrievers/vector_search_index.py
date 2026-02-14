#from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import MongoDBAtlasVectorSearch
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from pymongo import MongoClient
from dotenv import load_dotenv
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

load_dotenv()


model = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
ATLAS_CONNECTION_STRING = os.getenv("ATLAS_CONNECTION_STRING")
DB_NAME = os.getenv("DB_NAME")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")
ATLAS_VECTOR_SEARCH_INDEX_NAME= os.getenv("ATLAS_VECTOR_SEARCH_INDEX_NAME")

# Connect to your Atlas cluster
client = MongoClient(ATLAS_CONNECTION_STRING, tlsAllowInvalidCertificates=True)

# Define collection and index name
collection = client[DB_NAME][COLLECTION_NAME]

if client:
    print("Connected to MongoDB Atlas")
    print(client.list_database_names())

# Load the sample data (PDF document)
loader = PyPDFLoader("https://webassets.mongodb.com/MongoDB_Multi_Doc_Transactions.pdf")
data= loader.load()

# Split PDF into documents
spliter_text=RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=20) 
docs= spliter_text.split_documents(data)

# Print the first document
print(docs[0].page_content[:500])

# Instantiate the vector store
vector_store = MongoDBAtlasVectorSearch.from_documents(
    documents=docs,
    embedding=embeddings,
    collection=collection,
    index_name=ATLAS_VECTOR_SEARCH_INDEX_NAME
)

    
# Instantiate Atlas Vector Search as a retriever

retriever = vector_store.as_retriever(
    search_type= "similarity",
    search_kwargs={"k": 1}
)

# Define a prompt template
template = """
Use the following piece of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
{context}
Quesion: {question}
"""

custom_rag_prompt = PromptTemplate.from_template(template)
 

# Construct a chain to answer questions on your data
rag_chain = (
    {"context": retriever,"question": RunnablePassthrough()}
    | custom_rag_prompt
    | model
    | StrOutputParser
)

# Prompt the chain to answer a question
# def query_data(query):
#     #question = "How can I secure my MongoDB Atlas cluster?"
#     answer = rag_chain.invoke(query)
#     print("Question: \n", query)
#     print("Answer: \n", answer)
#     return answer

