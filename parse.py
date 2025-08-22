from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

def load_prompt_from_markdown(file_path):
    """Load prompt template from markdown file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read().strip()
    except FileNotFoundError:
        print(f"Error: Could not find the file {file_path}")
        return None
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None

# Load the system prompt from markdown file
prompt_path = "C:\Users\Administrator\Desktop\scrapper\prompt_v1.md"
system_prompt_template = load_prompt_from_markdown(prompt_path)

if system_prompt_template is None:
    print("Failed to load system prompt. Exiting...")
    exit(1)

# Get OpenAI API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    print("Error: OPENAI_API_KEY not found in environment variables")
    exit(1)

# Initialize OpenAI GPT model
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0,
    api_key=OPENAI_API_KEY
)

# Create prompt template
prompts = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(system_prompt_template),
    HumanMessagePromptTemplate.from_template("Dom Content: {dom_content}\n\nDescription: {parse_description}")
])

# Create the chain
chain = prompts | llm | StrOutputParser()

# Function to process content
def extract_information(dom_content, parse_description):
    """Extract information using the chain"""
    try:
        result = chain.invoke({
            "dom_content": dom_content,
            "parse_description": parse_description
        })
        return result
    except Exception as e:
        print(f"Error processing request: {e}")
        return None


