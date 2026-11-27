from langchain.agents import create_agent
from langchain.messages import HumanMessage
import os 

#structured output
from pydantic import BaseModel

#openrouter compatible chat
from langchain_openrouter import ChatOpenRouter

#tools
from langchain.tools import tool

#environ vrs
import os
from dotenv import load_dotenv

from langfuse import get_client
# langfuse = get_client()

# Load environment variables from .env file
load_dotenv(override=True)

# Structred Response example
# class ProjectInfo(BaseModel):
#     project_name: str
#     description: str
#     host_institution: str
#     key_people: list[str]


#tool example
from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

tavily_client = TavilyClient()
@tool
def web_search(query: str, max_results = 1) -> Dict[str, Any]:
    """Search the web for information"""
    return tavily_client.search(query, max_results=max_results)
# web_search.invoke("Who is the current mayor of San Francisco?")


# Initialize the model with OpenRouter
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.1,
)

from langfuse.langchain import CallbackHandler
langfuse_handler = CallbackHandler()

# Create the agent
agent = create_agent(
    model=model,
    system_prompt = "You are a helpful assistant tasking with searching for information.",
    tools = [web_search],
    # response_format = ProjectInfo
).with_config(
    {"callbacks": [langfuse_handler],
     "run_name": "run-observability"})


question = HumanMessage(
    content="What are the latest trends in Open-source observabilty tools for AI Applications?")


from langfuse import propagate_attributes
import uuid

with propagate_attributes(
    user_id="admin",
    # session_id=str(uuid.uuid4()),
    session_id="observability",
    tags=["prod"],
):
    response = agent.invoke(
        {"messages": [question]}
        )


# from pprint import pprint
# project_info = response['structured_response']
# pprint(project_info)

# langfuse.flush()