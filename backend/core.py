import os 
from typing import Any, Dict 

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model  # initiate a chat client to use llm 
from langchain.messages import ToolMessage  # Retreival tool
from langchain.tools import tool
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings  # turn query into vector before we get answer
from openai import OpenAI

load_dotenv() 

# Initialize embeddings (same as ingestion.py)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Initialize the vector store
vectorstore = PineconeVectorStore(
    index_name="langchain-docs-2025", embedding = embeddings 
)

# Initialize chat model 
model = init_chat_model("gpt-5.2", model_provider="openai")

# if content_and_retrieval then it returns 2 values, if content, it return 1 value

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve relevant documentation to help answer user queries about langchain"""
    # Retrieve top 4 most similar documents
    retrieved_docs = vectorstore.as_retriever().invoke(query, k = 4)

    # Serialize documents for the model
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'unknown')}\n\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )

    # Return both serialized content and raw documents (LLM can not understand artifact/retrieveddoc but can understand serialized/plaintext)
    return serialized, retrieved_docs


def run_llm(query: str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer a query using retrieved documentation.

    Args:
        query: The User's question

    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of retrieved documents
    """
    
    # Create the agent with retrieval tool
    system_prompt = (
        "You are a helpful AI assistant that answers questions about langchain documentation."
        "You have access to a tool that retrieves relevant documentation."
        "Use the tool to find relevant information before answering questions."
        "Always cite the sources you use in your answer."
        "If you can not find the answer in the retrieved documentation, say no."
    )

    agent = create_agent(model, tools = [retrieve_context], system_prompt=system_prompt)

    # Build messages List
    messages = [{"role": "user", "content": query}]

    # Invoke the agent
    response = agent.invoke({"messages": messages})

    # Extract the answer from the last AI message
    answer = response["messages"][-1].content

    # Extract context documents from ToolMessage artifacts
    context_docs = []
    for message in response["messages"]:
        # Check if this is a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            # The artifact should contain the list of document objects
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)

    return {
        "answer": answer,
        "context": context_docs
    }


if __name__ == '__main__':
    result = run_llm(query="what are deep agents")
    print(result)