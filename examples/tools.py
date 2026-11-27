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

# Load environment variables from .env file
load_dotenv(override=True)

# Structred Response example
class ProjectInfo(BaseModel):
    project_name: str
    description: str
    host_institution: str


#tool example
@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5


# Initialize the model with OpenRouter
model = ChatOpenRouter(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    temperature=0.1,
)

# Create the agent
agent = create_agent(
    model=model,
    system_prompt = "You are a helpful assistant",
    tools = [square_root]
    #response_format = ProjectInfo
)

#structured reponse
# question = HumanMessage(content = "What is the CARDINAL-DATA Project?")
# response = agent.invoke({"messages" : [question]})
# project_info = response['structured_response']
# print(f"The project {project_info.project_name}, is described as {project_info.description}")

#tools
from pprint import pprint

question = HumanMessage(
    content="What is the square root of 467?")

response = agent.invoke(
    {"messages": [question]}
)

pprint(response['messages'][-1].content)
pprint(response['messages'])
pprint(response["messages"][1].tool_calls)