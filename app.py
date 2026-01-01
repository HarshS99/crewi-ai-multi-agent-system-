import os
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["ANONYMIZED_TELEMETRY"] = "false"

import streamlit as st
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="CrewAI Multi-Agent System",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e293b;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    .agent-box {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: #3b82f6;
        color: white;
        border: none;
        padding: 0.6rem 1.2rem;
        border-radius: 6px;
        font-weight: 500;
    }
    .stButton>button:hover {
        background: #2563eb;
    }
</style>
""", unsafe_allow_html=True)

class GroqLLM:
    def __init__(self, model: str, temperature: float = 0.7):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")
        
        self.llm = ChatOpenAI(
            openai_api_base="https://api.groq.com/openai/v1",
            openai_api_key=api_key,
            model_name=model,
            temperature=temperature,
            max_tokens=8000
        )
    
    def get_llm(self):
        return self.llm

class AgentFactory:
    def __init__(self, llm):
        self.llm = llm
    
    def create_agent(self, role: str, goal: str, backstory: str):
        return Agent(
            role=role,
            goal=goal,
            backstory=backstory,
            llm=self.llm,
            verbose=True,
            allow_delegation=False
        )

def run_research_crew(topic: str, llm):
    factory = AgentFactory(llm)
    
    researcher = factory.create_agent(
        role=f"Senior Research Specialist for {topic}",
        goal=f"Find comprehensive and accurate information about {topic} with focus on recent developments",
        backstory="You are an experienced research specialist with talent for finding relevant information from various sources. You excel at organizing information clearly."
    )
    
    analyst = factory.create_agent(
        role=f"Data Analyst and Report Writer for {topic}",
        goal="Analyze research findings and create comprehensive, well-structured reports",
        backstory="You are a skilled analyst with background in data interpretation and technical writing. You identify patterns and extract meaningful insights."
    )
    
    research_task = Task(
        description=f"Research the current landscape for {topic}. Include key developments, trends, statistics, and main players.",
        expected_output="Comprehensive research document with organized findings and data",
        agent=researcher
    )
    
    analysis_task = Task(
        description=f"Analyze the research findings about {topic} and create a detailed report with insights and recommendations.",
        expected_output="Professional analysis report with clear insights and actionable recommendations",
        agent=analyst,
        context=[research_task]
    )
    
    crew = Crew(
        agents=[researcher, analyst],
        tasks=[research_task, analysis_task],
        process=Process.sequential,
        verbose=True
    )
    
    return crew.kickoff()

def run_coding_crew(requirement: str, language: str, llm):
    factory = AgentFactory(llm)
    
    developer = factory.create_agent(
        role=f"Full-Stack Software Architect with expertise in {language}",
        goal="Write clean, efficient, production-ready code following best practices",
        backstory=f"You are an expert {language} developer with deep knowledge of software architecture, design patterns, and best practices."
    )
    
    task = Task(
        description=f"Develop {language} solution for: {requirement}\n\nProvide clean code with documentation, error handling, and usage examples.",
        expected_output=f"Complete {language} implementation with detailed documentation",
        agent=developer
    )
    
    crew = Crew(
        agents=[developer],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )
    
    return crew.kickoff()

def run_analysis_crew(data: str, llm):
    factory = AgentFactory(llm)
    
    analyst = factory.create_agent(
        role="Senior Business Intelligence Analyst",
        goal="Extract actionable insights from data and provide strategic recommendations",
        backstory="You specialize in data analysis, identifying patterns, and translating complex data into clear business insights."
    )
    
    task = Task(
        description=f"Analyze this data:\n\n{data}\n\nProvide summary, key metrics, trends, insights, and actionable recommendations.",
        expected_output="Comprehensive analysis report with findings and strategic recommendations",
        agent=analyst
    )
    
    crew = Crew(
        agents=[analyst],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )
    
    return crew.kickoff()

def format_result(result):
    if hasattr(result, 'raw'):
        return str(result.raw)
    elif hasattr(result, 'output'):
        return str(result.output)
    return str(result)

if 'history' not in st.session_state:
    st.session_state.history = []

MODELS = {
    "llama-3.3-70b-versatile": "Llama 3.3 70B (Best)",
    "llama-3.1-8b-instant": "Llama 3.1 8B (Fast)",
    "llama3-70b-8192": "Llama 3 70B",
    "llama3-8b-8192": "Llama 3 8B",
    "mixtral-8x7b-32768": "Mixtral 8x7B",
    "gemma2-9b-it": "Gemma 2 9B",
}

api_key_from_env = os.environ.get("GROQ_API_KEY", "")

with st.sidebar:
    st.markdown("### Configuration")
    
    api_key = st.text_input(
        "Groq API Key",
        value=api_key_from_env if api_key_from_env else "",
        type="password",
        help="Get from console.groq.com"
    )
    
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
    else:
        st.error("✗ API Key Required")
    
    st.markdown("---")
    
    model = st.selectbox("Model", list(MODELS.keys()), format_func=lambda x: MODELS[x])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
    
    st.markdown("---")
    st.markdown("### Statistics")
    
    col1, col2 = st.columns(2)
    col1.metric("Total Tasks", len(st.session_state.history))
    col2.metric("Success", "100%" if st.session_state.history else "0%")
    
    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

st.markdown('<h1 class="main-title">CrewAI Multi-Agent System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Collaborative AI agents powered by Groq</p>', unsafe_allow_html=True)

if not api_key:
    st.warning("⚠️ Enter your Groq API key in the sidebar")
    st.info("💡 Get your free API key from [console.groq.com](https://console.groq.com)")
    st.stop()

try:
    groq_llm = GroqLLM(model, temperature)
    llm = groq_llm.get_llm()
except Exception as e:
    st.error(f"❌ Initialization failed: {str(e)}")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Research & Analysis", "Code Generation", "Data Analysis", "History"])

with tab1:
    st.markdown("### Research & Analysis Crew")
    
    st.markdown("""
    <div class="agent-box">
        <strong>Agents:</strong> Research Specialist → Data Analyst<br>
        <strong>Process:</strong> Research gathering → Analysis → Report generation
    </div>
    """, unsafe_allow_html=True)
    
    topic = st.text_area(
        "Research Topic",
        placeholder="Example: AI-powered healthcare solutions market analysis",
        height=100
    )
    
    if st.button("🚀 Start Research", key="research_btn"):
        if topic:
            with st.spinner("🤖 Agents working..."):
                try:
                    result = run_research_crew(topic, llm)
                    output = format_result(result)
                    
                    st.session_state.history.append({
                        "type": "Research",
                        "input": topic,
                        "output": output,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    st.success("✅ Research completed")
                    st.markdown("### 📊 Results")
                    st.markdown(output)
                    
                    st.download_button(
                        "📥 Download Report",
                        data=output,
                        file_name=f"research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown"
                    )
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Enter a research topic")

with tab2:
    st.markdown("### Code Generation Crew")
    
    st.markdown("""
    <div class="agent-box">
        <strong>Agent:</strong> Full-Stack Software Architect<br>
        <strong>Expertise:</strong> Production-ready code with best practices
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        requirement = st.text_area(
            "Code Requirements",
            placeholder="Example: Create a REST API client with retry logic and rate limiting",
            height=120
        )
    
    with col2:
        language = st.selectbox(
            "Language",
            ["Python", "JavaScript", "TypeScript", "Go", "Java"]
        )
    
    if st.button("🚀 Generate Code", key="code_btn"):
        if requirement:
            with st.spinner(f"💻 Generating {language} code..."):
                try:
                    result = run_coding_crew(requirement, language, llm)
                    output = format_result(result)
                    
                    st.session_state.history.append({
                        "type": "Code",
                        "input": requirement,
                        "output": output,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    st.success("✅ Code generated")
                    st.markdown("### 💻 Generated Code")
                    st.code(output, language=language.lower())
                    
                    extensions = {"Python": "py", "JavaScript": "js", "TypeScript": "ts", "Go": "go", "Java": "java"}
                    st.download_button(
                        "📥 Download Code",
                        data=output,
                        file_name=f"code_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{extensions[language]}",
                        mime="text/plain"
                    )
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Describe code requirements")

with tab3:
    st.markdown("### Data Analysis Crew")
    
    st.markdown("""
    <div class="agent-box">
        <strong>Agent:</strong> Senior Business Intelligence Analyst<br>
        <strong>Expertise:</strong> Data interpretation and strategic insights
    </div>
    """, unsafe_allow_html=True)
    
    use_example = st.checkbox("Use example data")
    
    if use_example:
        example_data = """Q1 2024 Metrics:
Revenue: $2,450,000 (+18% YoY)
Customers: 12,500 (Target: 10,000)
Churn Rate: 8.5%
CAC: $245
LTV: $3,200

Regional:
- North America: $1,350,000 (55%)
- Europe: $735,000 (30%)
- Asia-Pacific: $365,000 (15%)"""
        
        data = st.text_area("Data", value=example_data, height=200, disabled=True)
    else:
        data = st.text_area("Data", placeholder="Paste your data here", height=200)
    
    if st.button("🚀 Analyze Data", key="analyze_btn"):
        if data:
            with st.spinner("📊 Analyzing..."):
                try:
                    result = run_analysis_crew(data, llm)
                    output = format_result(result)
                    
                    st.session_state.history.append({
                        "type": "Analysis",
                        "input": data[:100] + "...",
                        "output": output,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    st.success("✅ Analysis complete")
                    st.markdown("### 📈 Analysis Report")
                    st.markdown(output)
                    
                    st.download_button(
                        "📥 Download Report",
                        data=output,
                        file_name=f"analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown"
                    )
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Provide data to analyze")

with tab4:
    st.markdown("### Task History")
    
    if st.session_state.history:
        st.markdown(f"**Total tasks:** {len(st.session_state.history)}")
        
        for idx, item in enumerate(reversed(st.session_state.history)):
            with st.expander(f"{item['type']} - {item['timestamp']}"):
                st.markdown(f"**Input:** {item['input']}")
                st.markdown("**Output:**")
                st.text(item['output'][:500] + ("..." if len(item['output']) > 500 else ""))
                
                st.download_button(
                    "📥 Download",
                    data=item['output'],
                    file_name=f"{item['type'].lower()}_{item['timestamp'].replace(' ', '_').replace(':', '')}.txt",
                    key=f"dl_{idx}"
                )
    else:
        st.info("📭 No history yet. Complete a task to see it here.")

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; padding: 1rem;'>Built with CrewAI & Groq</div>",
    unsafe_allow_html=True
)