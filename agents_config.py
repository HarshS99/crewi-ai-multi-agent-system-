from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
import os

class AgentSystem:
    def __init__(self, model: str, temperature: float = 0.7):
        self.model = model
        self.temperature = temperature
        self.llm = self._create_llm()
    
    def _create_llm(self):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found")
        
        return ChatOpenAI(
            openai_api_base="https://api.groq.com/openai/v1",
            openai_api_key=api_key,
            model_name=self.model,
            temperature=self.temperature,
            max_tokens=4096
        )
    
    def _create_agent(self, role: str, goal: str, backstory: str, max_iter: int = 3):
        return Agent(
            role=role,
            goal=goal,
            backstory=backstory,
            llm=self.llm,
            verbose=True,
            allow_delegation=False,
            max_iter=max_iter
        )
    
    def create_researcher(self):
        return self._create_agent(
            role="Senior Research Analyst",
            goal="Research topics thoroughly and provide comprehensive, accurate information",
            backstory="Expert researcher with 15+ years of experience in data gathering and analysis. Known for delivering precise, well-structured insights."
        )
    
    def create_writer(self):
        return self._create_agent(
            role="Professional Content Writer",
            goal="Create engaging, well-structured, and audience-appropriate content",
            backstory="Award-winning writer skilled in adapting tone and style for different audiences. Expert in creating compelling narratives."
        )
    
    def create_editor(self):
        return self._create_agent(
            role="Senior Content Editor",
            goal="Perfect content through meticulous review and enhancement",
            backstory="Veteran editor with exceptional attention to detail. Transforms good content into exceptional, publication-ready material.",
            max_iter=2
        )
    
    def create_coder(self):
        return self._create_agent(
            role="Senior Software Engineer",
            goal="Write clean, efficient, production-ready code with best practices",
            backstory="Full-stack developer with expertise across multiple languages and frameworks. Known for writing maintainable, well-documented code."
        )
    
    def create_analyst(self):
        return self._create_agent(
            role="Senior Data Analyst",
            goal="Extract actionable insights from data and present clear recommendations",
            backstory="Data science expert specializing in statistical analysis and business intelligence. Transforms complex data into clear insights."
        )
    
    def create_consultant(self):
        return self._create_agent(
            role="Business Consultant",
            goal="Provide strategic advice and solve complex problems",
            backstory="Strategic consultant with expertise in problem-solving and decision-making. Delivers practical, actionable recommendations."
        )
    
    def run_content_crew(self, topic: str, content_type: str = "Article"):
        researcher = self.create_researcher()
        writer = self.create_writer()
        editor = self.create_editor()
        
        research_task = Task(
            description=f"""Research comprehensively: {topic}
            
            Deliver:
            - Background and context
            - Current trends and statistics
            - Key facts and data points
            - Expert perspectives
            - Future implications
            
            Ensure accuracy and depth.""",
            expected_output="Detailed research report with verified facts and insights",
            agent=researcher
        )
        
        writing_task = Task(
            description=f"""Create a compelling {content_type} about: {topic}
            
            Requirements:
            - Engaging introduction with hook
            - Well-organized body (4-6 sections)
            - Data-driven insights
            - Clear, professional tone
            - Strong conclusion
            - 800-1200 words
            
            Use research findings effectively.""",
            expected_output=f"Complete {content_type} in markdown format",
            agent=writer
        )
        
        editing_task = Task(
            description=f"""Polish the {content_type} to perfection:
            
            - Eliminate all errors
            - Enhance clarity and flow
            - Improve structure and formatting
            - Ensure consistent tone
            - Add compelling headlines
            - Make publication-ready""",
            expected_output="Polished, professional, publication-ready content",
            agent=editor
        )
        
        crew = Crew(
            agents=[researcher, writer, editor],
            tasks=[research_task, writing_task, editing_task],
            process=Process.sequential,
            verbose=True
        )
        
        return crew.kickoff()
    
    def run_coding_crew(self, requirement: str, language: str, include_tests: bool = False):
        coder = self.create_coder()
        
        test_requirement = "\n- Comprehensive unit tests" if include_tests else ""
        
        task = Task(
            description=f"""Develop {language} solution for:
            
            {requirement}
            
            Deliver:
            - Clean, efficient code
            - Comprehensive documentation
            - Error handling
            - Type hints/annotations
            - Usage examples{test_requirement}
            - Best practices compliance
            
            Production-ready quality.""",
            expected_output=f"Complete {language} implementation with documentation",
            agent=coder
        )
        
        crew = Crew(
            agents=[coder],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )
        
        return crew.kickoff()
    
    def run_analysis_crew(self, data: str):
        analyst = self.create_analyst()
        
        task = Task(
            description=f"""Analyze this data comprehensively:
            
            {data}
            
            Provide:
            - Executive summary
            - Key metrics and KPIs
            - Trend analysis
            - Pattern identification
            - Statistical insights
            - Risk assessment
            - Actionable recommendations
            - Visual data suggestions
            
            Clear, business-focused analysis.""",
            expected_output="Comprehensive analysis report with actionable insights",
            agent=analyst
        )
        
        crew = Crew(
            agents=[analyst],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )
        
        return crew.kickoff()
    
    def run_quick_task(self, task_description: str):
        consultant = self.create_consultant()
        
        task = Task(
            description=f"""{task_description}
            
            Deliver professional, complete response.""",
            expected_output="High-quality task completion",
            agent=consultant
        )
        
        crew = Crew(
            agents=[consultant],
            tasks=[task],
            process=Process.sequential,
            verbose=True
        )
        
        return crew.kickoff()