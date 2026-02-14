## Project: DocumentBridge_MultiAgent (Agentic RAG)

This Python application implements an Intelligent Agent that uses query analysis to dynamically select between multiple retrieval sources. It combines local document processing with real-time web data ingestion to provide accurate, context-aware answers.

---

## 🚀 Main Functionality

- **Autonomous Agentic Reasoning**: Uses a LangChain Agent to analyze user queries and determine the most appropriate retrieval strategy.
- **Multi-Source Retrieval (Hybrid RAG)**: 
    - **Primary**: Internal technical documentation stored in **MongoDB Atlas Vector Search**.
    - **Secondary**: Dynamic web scraping of specific documentation sites using **ChromaDB** as an ephemeral knowledge supplement.
- **Intelligent Query Routing**: Logic-based tool invocation ensuring the agent only uses the necessary resources to solve a task.
- **PDF & Web Ingestion**: Automatically processes PDF documents and scrapes HTML content for real-time indexing.

---

## 🛠️ Technology Used

- **Framework**: [LangChain](https://www.langchain.com/) (Core orchestration, Agents, and LCEL)
- **Language**: Python 3.x
- **LLMs**: 
    - [Groq](https://groq.com/) (Llama 3.3 70B & Llama 3.1 8B)
    - [Ollama](https://ollama.com/) (Alternative for local execution via `agent_ollama.py`)
- **Vector Databases**: 
    - **MongoDB Atlas**: Used for high-scale, persistent vector storage.
    - **ChromaDB**: Used for local, high-speed vector storage of ephemeral web data.
- **Embeddings**: [HuggingFace](https://huggingface.co/) (`BAAI/bge-small-en-v1.5`)
- **Document Loading**: `PyPDFLoader` for local files and `WebBaseLoader` for web scraping.
- **Environment Management**: `python-dotenv` for secure API key handling.

---

## 📊 System Architecture & Data Flow

### **High-Level Data Flow**

```mermaid
graph TD
    User([User Query]) --> Agent{Intelligent Agent}
    Agent -->|Query Analysis| ToolSelection{Tool Selection}
    
    subgraph "Retrieval Sources"
        ToolSelection -->|Vector Search| MongoDB[(MongoDB Atlas)]
        ToolSelection -->|Web Search| Crawler[Web Search Chain]
        Crawler -->|Scraping| WebDoc[External Web Docs]
        WebDoc -->|Indexing| Chroma[(ChromaDB)]
    end

    MongoDB -->|Context| Agent
    Chroma -->|Context| Agent
    
    Agent -->|Final Synthesis| Response([User Answer])
```

### **Agent-Tool Interaction Sequence**

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent (LLM)
    participant V as Vector Search Tool
    participant W as Web Search Tool

    U->>A: Natural Language Query
    Note over A: Analyzes Intent
    alt Requires Internal Knowledge
        A->>V: Search internal docs
        V-->>A: Contextual Results
    else Requires External/Recent Knowledge
        A->>W: Scrape Web Documentation
        W-->>A: Contextual Results
    end
    Note over A: Synthesizes Answer
    A->>U: Final Response
```

---

## 🔄 Detailed Process

1. **User Request**: The user submits a natural language question via the agent.
2. **Analysis**: The LLM Agent processes the query and decides which tool to invoke:
    - `vector_search_query`: For internal, pre-indexed PDF documentation.
    - `web_search`: For supplementary or updated web-based documentation.
3. **Retrieval Phase**:
    - **Internal**: Fetches relevant document chunks from the MongoDB cluster.
    - **Web**: Scrapes the target URL, splits text into chunks, indexes them in ChromaDB, and performs a similarity search.
4. **Synthesis**: The retrieved context is passed back to the LLM.
5. **Final Response**: The Agent synthesizes the information from all sources to provide a comprehensive answer.


---

## 📦 Installation & Setup

### **Install Python** ![Python](img/python_65.png)

A [Quick Guide for Installing](https://github.com/PackeTsar/Install-Python/blob/master/README.md#install-python-) Python on Common Operating Systems.

### Create a virtual environment:

**MacOS/Linux**:
```bash
python3 -m venv env
```
**Windows**:
```bash
python -m venv env
```

### Activate the virtual environment:
**MacOS/Linux**:
```bash
source env/bin/activate
```
**Windows**:
```bash
.\env\Scripts\activate
```

### Installation:
Install the necessary dependencies:
```bash
pip3 install -r requirements.txt
pip3 install -U langchain-community langchain-openai langchain-groq
```

---

## 🔑 Configuration

1. Obtain an **OpenAI API Key** and **Groq API Key**.
2. Configure your **MongoDB Atlas** connection string.
3. Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_openai_key
GROQ_API_KEY=your_groq_key
ATLAS_CONNECTION_STRING=your_mongodb_uri
DB_NAME=your_db_name
COLLECTION_NAME=your_collection_name
ATLAS_VECTOR_SEARCH_INDEX_NAME=vector_index
```

---

## 🏃 Execution

**Run the Agent**:
```bash
python3 main.py
```

**Run Web Interface (if applicable)**:
```bash
streamlit run app.py
```
