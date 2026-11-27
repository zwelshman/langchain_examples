from langchain.agents import create_agent
from langchain.messages import HumanMessage
import os 
from pprint import pprint

#structured output
from pydantic import BaseModel

#openrouter compatible chat
from langchain_openrouter import ChatOpenRouter

#tools
from langchain.tools import tool

#environ vrs
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(override=True)

# Structred Response example
class ProjectInfo(BaseModel):
    project_name: str
    description: str
    host_institution: str


#tool example
from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

tavily_client = TavilyClient()
@tool
def web_search(query: str) -> Dict[str, Any]:
    """Search the web for information"""
    return tavily_client.search(query)
# web_search.invoke("Who is the current mayor of San Francisco?")


# Initialize the model with OpenRouter
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.1,
)

#memory
from langgraph.checkpoint.memory import InMemorySaver  

# Create the agent
agent = create_agent(
    model=model,
    # system_prompt = "You are a helpful assistant",
    # tools = [web_search]
    checkpointer=InMemorySaver(),  
)

question = HumanMessage(content="For the purposes of this i like red")
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [question]},
    config,  
)

pprint(response["messages"][-1].content)

question = HumanMessage(content="What's my favourite colour?")

response = agent.invoke(
    {"messages": [question]},
    config,  
)

pprint(response["messages"][-1].content)

