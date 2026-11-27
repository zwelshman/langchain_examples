from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
from langchain_openrouter import ChatOpenRouter
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import os
from dotenv import load_dotenv
from typing import List, Dict, Any
from pprint import pprint

# Load environment variables from .env file
load_dotenv(override=True)

# ============================================================
# STRUCTURED OUTPUT MODELS
# ============================================================

class ResearchStudyPlan(BaseModel):
    """Structured output for a research study plan"""
    study_title: str = Field(description="Title of the research study")
    objectives: List[str] = Field(description="List of research objectives")
    methodology: str = Field(description="Research methodology description")
    data_sources: List[str] = Field(description="Required data sources")
    analysis_plan: str = Field(description="Statistical analysis plan")
    timeline: str = Field(description="Estimated timeline")
    ethical_considerations: List[str] = Field(description="Ethical considerations")
    resources_needed: List[str] = Field(description="Resources required")

class CodebaseMap(BaseModel):
    """Structured output for codebase mapping"""
    project_structure: Dict[str, List[str]] = Field(description="Directory structure with files")
    key_modules: List[str] = Field(description="Key modules to implement")
    data_models: List[str] = Field(description="Data models needed")
    api_endpoints: List[str] = Field(description="API endpoints to create")
    dependencies: List[str] = Field(description="External dependencies")
    configuration_files: List[str] = Field(description="Configuration files needed")
    test_strategy: str = Field(description="Testing approach")

# ============================================================
# AGENT 1: Research Protocol → Research Study Plan
# ============================================================

research_protocol_agent = create_agent(
    model=ChatOpenRouter(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0.1,
    ),
    system_prompt="""You are an expert research methodologist. Convert research protocols into detailed, 
    actionable research study plans. Be specific about methodology, data sources, analysis approaches, 
    and practical considerations. Output must match the ResearchStudyPlan schema exactly.""",
    response_format=ResearchStudyPlan
)

# ============================================================
# AGENT 2: Research Study Plan → Codebase Map
# ============================================================

codebase_mapper_agent = create_agent(
    model=ChatOpenRouter(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0.1,
    ),
    system_prompt="""You are a senior software architect specializing in research data platforms. 
    Convert research study plans into concrete codebase architectures. Specify project structure, 
    modules, data models, APIs, dependencies, and testing strategy. Output must match the CodebaseMap schema exactly.""",
    response_format=CodebaseMap
)

# ============================================================
# MULTI-AGENT PIPELINE
# ============================================================

def run_multi_agent_pipeline(research_protocol: str) -> Dict[str, Any]:
    """
    Run the two-agent pipeline:
    1. Research Protocol → Research Study Plan
    2. Research Study Plan → Codebase Map
    """
    
    print("=" * 60)
    print("STEP 1: Research Protocol → Research Study Plan")
    print("=" * 60)
    
    # Agent 1: Generate study plan
    question1 = HumanMessage(content=f"""
    Convert this research protocol into a detailed research study plan:
    
    {research_protocol}
    """)
    
    response1 = research_protocol_agent.invoke({"messages": [question1]})
    study_plan: ResearchStudyPlan = response1['structured_response']
    
    print(f"\nStudy Title: {study_plan.study_title}")
    print(f"Objectives: {study_plan.objectives}")
    print(f"Methodology: {study_plan.methodology}")
    print(f"Data Sources: {study_plan.data_sources}")
    print(f"Analysis Plan: {study_plan.analysis_plan}")
    print(f"Timeline: {study_plan.timeline}")
    print(f"Ethical Considerations: {study_plan.ethical_considerations}")
    print(f"Resources Needed: {study_plan.resources_needed}")
    
    print("\n" + "=" * 60)
    print("STEP 2: Research Study Plan → Codebase Map")
    print("=" * 60)
    
    # Agent 2: Generate codebase map from study plan
    study_plan_summary = f"""
    Study Title: {study_plan.study_title}
    Objectives: {', '.join(study_plan.objectives)}
    Methodology: {study_plan.methodology}
    Data Sources: {', '.join(study_plan.data_sources)}
    Analysis Plan: {study_plan.analysis_plan}
    Timeline: {study_plan.timeline}
    Ethical Considerations: {', '.join(study_plan.ethical_considerations)}
    Resources Needed: {', '.join(study_plan.resources_needed)}
    """
    
    question2 = HumanMessage(content=f"""
    Convert this research study plan into a codebase architecture:
    
    {study_plan_summary}
    """)
    
    response2 = codebase_mapper_agent.invoke({"messages": [question2]})
    codebase_map: CodebaseMap = response2['structured_response']
    
    print(f"\nProject Structure: {codebase_map.project_structure}")
    print(f"Key Modules: {codebase_map.key_modules}")
    print(f"Data Models: {codebase_map.data_models}")
    print(f"API Endpoints: {codebase_map.api_endpoints}")
    print(f"Dependencies: {codebase_map.dependencies}")
    print(f"Configuration Files: {codebase_map.configuration_files}")
    print(f"Test Strategy: {codebase_map.test_strategy}")
    
    return {
        "study_plan": study_plan.model_dump(),
        "codebase_map": codebase_map.model_dump()
    }

# ============================================================
# EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    # Example research protocol
    sample_protocol = """
    Title: Cardiovascular Risk Prediction Using Multi-Modal Health Data
    
    Background: Cardiovascular disease (CVD) remains the leading cause of death globally. 
    Current risk prediction models (e.g., QRISK3, ASCVD) use limited clinical variables. 
    We hypothesize that integrating electronic health records (EHR), genomic data, 
    imaging, and wearable device data will improve 10-year CVD risk prediction.
    
    Objectives:
    1. Develop a multi-modal CVD risk prediction model
    2. Validate against existing risk scores
    3. Assess clinical utility in diverse populations
    
    Design: Retrospective cohort study with prospective validation
    Population: Adults 40-75 years without prior CVD
    Data Sources: Primary care EHR, biobank genomics, cardiac imaging, wearables
    Outcomes: Composite of MI, stroke, cardiovascular death at 10 years
    Analysis: Machine learning (gradient boosting, neural nets) with nested cross-validation
    Ethics: IRB approval, data use agreements, patient consent for genomic data
    """
    
    result = run_multi_agent_pipeline(sample_protocol)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)