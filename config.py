import os
from datetime import datetime

class Config:
    GROQ_MODELS = {
        "llama-3.1-70b-versatile": "Llama 3.1 70B - Most Capable",
        "llama-3.1-8b-instant": "Llama 3.1 8B - Ultra Fast",
        "llama-3.2-90b-vision-preview": "Llama 3.2 90B - Vision Enabled",
        "mixtral-8x7b-32768": "Mixtral 8x7B - Long Context",
        "gemma2-9b-it": "Gemma 2 9B - Efficient"
    }
    
    CONTENT_TYPES = ["Article", "Blog Post", "Report", "Essay", "White Paper"]
    
    PROGRAMMING_LANGUAGES = {
        "Python": "py",
        "JavaScript": "js",
        "TypeScript": "ts",
        "Java": "java",
        "C++": "cpp",
        "Go": "go",
        "Rust": "rs",
        "Ruby": "rb",
        "PHP": "php",
        "Swift": "swift"
    }
    
    @staticmethod
    def set_api_key(api_key: str) -> bool:
        if api_key and api_key.startswith('gsk_'):
            os.environ["GROQ_API_KEY"] = api_key
            os.environ["OPENAI_API_KEY"] = api_key
            os.environ["OPENAI_API_BASE"] = "https://api.groq.com/openai/v1"
            return True
        return False
    
    @staticmethod
    def get_api_key() -> str:
        return os.environ.get("GROQ_API_KEY", "")
    
    @staticmethod
    def get_timestamp() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    @staticmethod
    def get_display_timestamp() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")