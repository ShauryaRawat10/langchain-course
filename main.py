import os 

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage 
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from operator import itemgetter

load_dotenv()

print("Initializing components...")

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="gpt-5.2")

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

# Top 3 documents from pinecone
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on following context:
    {context}
    Question: {question}
    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

# =====================================================================================
# IMPLEMENTATION 1: Without LCEL (Simple Function based approach)
# =====================================================================================
def retrieval_chain_without_lcel(query:str):
    # Without Langchain expression language: retrieve string and return response of llm 
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them and generates a response

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More variance and error prone
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)

    # Step 2: format_docs(docs)
    context = format_docs(docs)

    # Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    # Step 4: Invoke LLM with the formatted messages
    response = llm.invoke(messages)

    # Step 5: Return the content
    return response.content


# =====================================================================================
# IMPLEMENTATION 2: With LCEL (Langchain Expression Language) - Better approch
# =====================================================================================
def create_retrieval_chain_with_lcel():
    """
    Function type of Runnable
    Create a retrieval chain using (Langchain Expression Laguage)
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Bettere integration with Langchain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chain
    - Better debugging: Langchain provides better observablity tools

    StrOutputParser to access .content key of output
    retriever | format_docs | prompt_template => Langchain converts format_docs function into Runnable lambda underthehood even though its not runnable fun
    """
    
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm 
        | StrOutputParser()
    )
    return retrieval_chain




if __name__ == "__main__":
    print("Retrieving...")

    query = "what is pinecone in machine learning?"

    # =============================================
    # option 0: raw invocation without RAG
    # =============================================
    print("\n"+"=" * 70)
    print("IMEPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("\n"+"=" * 70)
    result_raw = llm.invoke( [HumanMessage(content=query)] )
    print("\nAnswer:")
    print(result_raw.content)

    # =============================================
    # option 1: use implementation without lcel (Disadv: Traces and debugging are separate for each call)
    # =============================================
    print('\n'+"="*70)
    print("Implementation 1: Without LCEL")
    print('\n'+"="*70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("Answer:")
    print(result_without_lcel)

    # =============================================
    # option 2: use implementation with lcel (Better approach)
    # =============================================
    print('\n'+"="*70)
    print("Implementation 2: With LCEL - Better Approach")
    print('\n'+"="*70)
    print("LCEL is better: Concise, declarative, Built-in Streaming, Built-in async, Easy to compose other chain, better production use")
    print('\n'+"="*70)
    
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)
