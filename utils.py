import streamlit as st
from config import Config

class SessionManager:
    
    @staticmethod
    def initialize():
        if 'history' not in st.session_state:
            st.session_state.history = []
        if 'api_key_valid' not in st.session_state:
            st.session_state.api_key_valid = False
        if 'selected_model' not in st.session_state:
            st.session_state.selected_model = list(Config.GROQ_MODELS.keys())[0]
        if 'temperature' not in st.session_state:
            st.session_state.temperature = 0.7
    
    @staticmethod
    def add_to_history(task_type: str, input_text: str, output_text: str, metadata: str = ""):
        st.session_state.history.append({
            "type": task_type,
            "input": input_text,
            "output": output_text,
            "metadata": metadata,
            "timestamp": Config.get_display_timestamp()
        })

class ResultFormatter:
    
    @staticmethod
    def format_output(result) -> str:
        if result:
            if hasattr(result, 'raw'):
                return str(result.raw)
            elif hasattr(result, 'output'):
                return str(result.output)
            else:
                return str(result)
        return "No output generated"
    
    @staticmethod
    def export_all_history(history: list) -> str:
        export_text = f"# CrewAI Generation History\n\n"
        export_text += f"Exported: {Config.get_display_timestamp()}\n\n"
        export_text += f"Total Generations: {len(history)}\n\n"
        export_text += "---\n\n"
        
        for idx, item in enumerate(history, 1):
            export_text += f"## Generation {idx}: {item['type']}\n\n"
            export_text += f"**Timestamp:** {item['timestamp']}\n\n"
            export_text += f"**Input:**\n{item['input']}\n\n"
            export_text += f"**Output:**\n{item['output']}\n\n"
            export_text += "---\n\n"
        
        return export_text