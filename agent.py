from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain.agents import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents.format_scratchpad.openai_tools import (
    format_to_openai_tool_messages,
)
from langchain.agents.output_parsers.openai_tools import OpenAIToolsAgentOutputParser
from langchain.agents import AgentExecutor
from retrievers.vector_search_index import rag_chain
import os
from retrievers.web_search import web_search_chain
os.environ["ANONYMIZED_TELEMETRY"] = "False"
load_dotenv()

# load the LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant", 
    groq_api_key=os.getenv("GROQ_API_KEY"),
    max_retries=3,
    timeout=60
)

# define the tool
@tool
def get_word_length(word: str) -> int:
    """Returns the length of a word."""
    return len(word)

get_word_length.invoke("abc")

@tool
def vector_search_query(query: str) -> str:
    """Returns the answer to a question based on the vector search index.
    If the retrieved context does not contain the answer, use the web_search tool once and then provide the best possible summary."""
    return rag_chain.invoke(query)

@tool
def web_search(query: str) -> str:
    """Search the web for general knowledge or current events if the internal documentation is insufficient."""
    return web_search_chain.invoke(query)

tools = [get_word_length, vector_search_query, web_search]

# create the prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful and efficient technical assistant. 
            When using tools, analyze the information provided and answer the user's question directly.
            If the information found in one tool call is sufficient to answer the question, provide a final response immediately.
            Do not repeat tool calls with similar queries if you already have the core information.
            If you don't know the answer after checking available sources, state that you don't know.""",
        ),
        ("user","{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ]
)

# bind the tool to the LLM

llm_with_tools= llm.bind_tools(tools)

# create the agent
agent =(
    {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_to_openai_tool_messages(
            x["intermediate_steps"]
        ),
    }
    | prompt
    | llm_with_tools
    | OpenAIToolsAgentOutputParser()
)


# run the agent
agent_executor = AgentExecutor(agent= agent, tools = tools, verbose= True)

def run_agent(query):
    answer= agent_executor.invoke({"input": query})
    return answer['output']
     

# answer = run_agent("How can I secure my MongoDB Atlas cluster?")
# print(answer['output'])