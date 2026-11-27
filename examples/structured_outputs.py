from langchain.agents import create_agent
from langchain.messages import HumanMessage
from pydantic import BaseModel
from langchain_openrouter import ChatOpenRouter
from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(override=True)

class ProjectInfo(BaseModel):
    project_name: str
    description: str
    host_institution: str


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
    response_format = ProjectInfo
)

question = HumanMessage(content = "What is the CARDINAL-DATA Project?")

response = agent.invoke({"messages" : [question]})

project_info = response['structured_response']

print(f"The project {project_info.project_name}, is described as {project_info.description}")