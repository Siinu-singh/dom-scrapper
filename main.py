import streamlit as st
from scrape import (
    scrape_website,
    extract_body_content,
    clean_body_content,
    split_dom_content,
)
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# PROMPT FILE NAME - Change this to your preferred file name
PROMPT_FILE = r"/Users/surajsingh/Downloads/scrapper with dom content - Copy/prompt_v1.md"

def load_prompt_from_markdown(file_path):
    """Load prompt template from markdown file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read().strip()
    except FileNotFoundError:
        st.error(f"Error: Could not find the file {file_path}")
        return None
    except Exception as e:
        st.error(f"Error reading file {file_path}: {e}")
        return None

@st.cache_resource
def initialize_llm():
    """Initialize and cache the LLM"""
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    if not OPENAI_API_KEY:
        st.error("Error: OPENAI_API_KEY not found in environment variables")
        return None
    
    return ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0,
        api_key=OPENAI_API_KEY
    )

@st.cache_data
def get_system_prompt():
    """Load and cache the system prompt"""
    if os.path.exists(PROMPT_FILE):
        return load_prompt_from_markdown(PROMPT_FILE)
    else:
        st.error(f"System prompt file '{PROMPT_FILE}' not found!")
        st.info(f"Please create '{PROMPT_FILE}' in your project directory.")
        return None

def extract_information_with_langchain(dom_content, parse_description):
    """Extract information using LangChain with markdown prompt"""
    
    # Get cached LLM and system prompt
    llm = initialize_llm()
    system_prompt_template = get_system_prompt()
    
    if llm is None or system_prompt_template is None:
        return None
    
    try:
        # Create prompt template
        prompts = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(system_prompt_template),
            HumanMessagePromptTemplate.from_template("Dom Content: {dom_content}\n\nDescription: {parse_description}")
        ])
        
        # Create the chain
        chain = prompts | llm | StrOutputParser()
        
        # Process the content
        result = chain.invoke({
            "dom_content": dom_content,
            "parse_description": parse_description
        })
        
        return result
        
    except Exception as e:
        st.error(f"Error processing request: {e}")
        return None

def process_dom_chunks(dom_chunks, parse_description):
    """Process multiple DOM chunks and combine results"""
    results = []
    
    # Create a progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, chunk in enumerate(dom_chunks):
        status_text.text(f"Processing chunk {i+1}/{len(dom_chunks)}...")
        
        # Extract information from this chunk
        result = extract_information_with_langchain(chunk, parse_description)
        
        if result and result.strip():  # Only add non-empty results
            results.append(result)
        
        # Update progress
        progress_bar.progress((i + 1) / len(dom_chunks))
    
    # Clear progress indicators
    progress_bar.empty()
    status_text.empty()
    
    return results

# Streamlit UI
st.set_page_config(page_title="AI Web Scraper", layout="wide")

st.title("AI Web Scraper")
st.markdown("---")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    
    # Check if system prompt exists
    if os.path.exists(PROMPT_FILE):
        st.success(f"System prompt loaded: {PROMPT_FILE}")
    else:
        st.error(f"Prompt file '{PROMPT_FILE}' not found")
        st.info(f"Please create '{PROMPT_FILE}' in your project directory")
    
    # Check API key
    if os.getenv("OPENAI_API_KEY"):
        st.success("OpenAI API key configured")
    else:
        st.error("OpenAI API key not found")
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("This tool uses LangChain and OpenAI to intelligently extract information from web pages.")

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("Scrape Website")
    url = st.text_input("Enter Website URL", placeholder="https://example.com")
    
    if st.button("Scrape Website", type="primary"):
        if url:
            with st.spinner("Scraping the website..."):
                try:
                    # Scrape the website
                    dom_content = scrape_website(url)
                    body_content = extract_body_content(dom_content)
                    cleaned_content = clean_body_content(body_content)
                    
                    # Store the DOM content in Streamlit session state
                    st.session_state.dom_content = cleaned_content
                    st.session_state.scraped_url = url
                    
                    st.success(f"Website scraped successfully! ({len(cleaned_content)} characters)")
                    
                except Exception as e:
                    st.error(f"Error scraping website: {str(e)}")
        else:
            st.warning("Please enter a valid URL")

with col2:
    st.header("Extract Information")
    
    if "dom_content" in st.session_state:
        st.info(f"Content loaded from: {st.session_state.get('scraped_url', 'Unknown URL')}")
        
        parse_description = st.text_area(
            "Describe what you want to extract",
            placeholder="e.g., Extract all product names, prices, and descriptions",
            height=100
        )
        
        # Advanced options
        with st.expander("Advanced Options"):
            chunk_processing = st.checkbox("Process content in chunks", value=True, help="Recommended for large pages")
            show_chunks = st.checkbox("Show processing details", value=False)
        
        if st.button("Extract Information", type="primary"):
            if parse_description:
                try:
                    if chunk_processing:
                        # Split content into chunks
                        dom_chunks = split_dom_content(st.session_state.dom_content)
                        
                        if show_chunks:
                            st.info(f"Processing {len(dom_chunks)} chunks...")
                        
                        # Process chunks
                        results = process_dom_chunks(dom_chunks, parse_description)
                        
                        if results:
                            # Combine results
                            final_result = "\n\n".join(results)
                            
                            st.subheader("Extracted Information:")
                            st.markdown(final_result)
                            
                            # Download option
                            st.download_button(
                                label="Download Results",
                                data=final_result,
                                file_name="extracted_information.txt",
                                mime="text/plain"
                            )
                            
                            if show_chunks:
                                with st.expander("View Individual Chunk Results"):
                                    for i, result in enumerate(results):
                                        st.markdown(f"**Chunk {i+1}:**")
                                        st.text(result)
                                        st.markdown("---")
                        else:
                            st.warning("No relevant information found matching your description.")
                    
                    else:
                        # Process entire content at once
                        with st.spinner("Processing with OpenAI..."):
                            result = extract_information_with_langchain(
                                st.session_state.dom_content, 
                                parse_description
                            )
                        
                        if result and result.strip():
                            st.subheader("Extracted Information:")
                            st.markdown(result)
                            
                            # Download option
                            st.download_button(
                                label="Download Results",
                                data=result,
                                file_name="extracted_information.txt",
                                mime="text/plain"
                            )
                        else:
                            st.warning("No relevant information found matching your description.")
                
                except Exception as e:
                    st.error(f"Error extracting information: {str(e)}")
                    st.info("Make sure your OpenAI API key is properly configured in your .env file")
            else:
                st.warning("Please describe what you want to extract")
    else:
        st.info("Please scrape a website first")

# Display DOM content if available
if "dom_content" in st.session_state:
    st.markdown("---")
    with st.expander("View Scraped Content"):
        st.text_area("DOM Content", st.session_state.dom_content, height=300)
        
        # Content statistics
        content_stats = {
            "Total Characters": len(st.session_state.dom_content),
            "Total Words": len(st.session_state.dom_content.split()),
            "Total Lines": len(st.session_state.dom_content.split('\n'))
        }
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Characters", content_stats["Total Characters"])
        with col2:
            st.metric("Words", content_stats["Total Words"])
        with col3:
            st.metric("Lines", content_stats["Total Lines"])