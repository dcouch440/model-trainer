import ast
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import initialize_agent, AgentType


@tool
def read_file(file_path: str) -> str:
    """
    Reads the content of a file given its path.

    Args:
        file_path (str): The path to the file to read.

    Returns:
        str: The content of the file, or an error message if reading fails.
    """
    try:
        with open(f"app/{file_path}", "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"


@tool
def extract_modules(code: str) -> list:
    """
    Extracts the list of imported modules from Python code.

    Args:
        code (str): The Python code to analyze.

    Returns:
        list: A list of module names, or an error message if parsing fails.
    """
    try:
        tree = ast.parse(code)
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    modules.add(node.module.split(".")[0])
        return list(modules)
    except Exception as e:
        return [f"Error parsing code: {str(e)}"]


class CodeOptimizationAgent:
    """
    A custom agent class for optimizing Python code.
    It can read files, extract modules, and provide optimization suggestions.
    """

    def __init__(self, ollama_model: str = "llama3.1"):
        """
        Initialize the CodeOptimizationAgent.

        Args:
            ollama_model (str): The name of the Ollama model to
            use (default: "llama3.1").
        """
        # Set up the Ollama language model
        self.llm = ChatOllama(model=ollama_model)

        # Define the tools available to the agent
        self.tools = [read_file, extract_modules]

        # Initialize the React agent
        self.agent = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,  # Enable verbose output for debugging
            handle_parsing_errors=True,  # Handle parsing errors gracefully
        )

    def analyze_file(self, file_path: str) -> str:
        """
        Analyze a Python file and return optimization suggestions and module
        information.

        Args:
            file_path (str): The path to the Python file to analyze.

        Returns:
            str: A formatted string with suggestions and modules used.
        """
        query = f"Analyze the file at {file_path}"
        response = self.agent.run(query)
        return response

    def get_module_tips(self, modules: list) -> str:
        """
        Get optimization tips for a list of modules.

        Args:
            modules (list): A list of module names.

        Returns:
            str: A formatted string with optimization tips.
        """
        module_list = ", ".join(modules)
        query = f"Provide optimization tips for these modules: {module_list}"
        response = self.agent.run(query)
        return response
