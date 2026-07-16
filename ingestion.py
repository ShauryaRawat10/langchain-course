import asyncio
from langchain_core.documents.base import Document
import os
import ssl  # for ssl context 
from typing import Any, Dict, List 

import certifi 
from dotenv import load_dotenv 

from langchain_text_splitters import RecursiveCharacterTextSplitter        # for splitting text into chunks 
from langchain_chroma import Chroma                                        # for chroma vector store (index everything locally, option 1) 
from langchain_core.documents import Document                              # for document object (process, text, split, embed)
from langchain_openai import OpenAIEmbeddings                              # for openai embeddings 
from langchain_pinecone import PineconeVectorStore                         # for pinecone vector store (index everything pinecone, option 2) 
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap         # for tavily crawl, extract, and map

from logger import (Colors, log_error, log_header, log_info, log_success, log_warning) #check logger class in logger.py

load_dotenv()

import os
print("cwd:", os.getcwd())
print("env exists:", os.path.exists(".env"))
print("key:", os.getenv("OPENAI_API_KEY"))

# Configure SSL context to use certifi certificates (Required for Tavily)
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


# Initialize class that we are using (50 documents at a time, 10 seconds between retries)
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small", show_progress_bar=False, chunk_size=50, retry_min_seconds=10
)

#local chroma db vector store
#chroma = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

#pinecone vector store
vectorstore = PineconeVectorStore(index_name="langchain-docs-2025", embedding=embeddings )
tavily_extract = TavilyExtract() 
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()


async def index_documents_async(documents: List[Document], batch_size:int = 50):
    """Process documents in batches asynchronously"""
    log_header("VECTOR STORE PHASE")
    log_info(
        f"VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    # Create batches
    batches = [
        documents[i: i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await vectorstore.aadd_documents(batch)
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True 

    # Process batches concurrently
    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]    
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batch)} batches successfully"
        )

async def main():
    """Main async function to orchestrate the entire process"""
    log_header("Starting Documentation Helper Ingestion")

    log_info(
        "TavilyCrawl: Starting to Crawl documentation from https://python.langchain.com/",
        Colors.PURPLE,
    )

    # Tavily crawler is langchain tool (5 level deep related to AI agents)
    res = tavily_crawl.invoke({
        "url": "https://python.langchain.com/",
        "max_depth": 5,
        "extract_depth": "advanced",
        "instructions": "content on ai agents"
    })

    # all_docs = res["results"]
    all_docs = [Document(page_content=result['raw_content'], metadata={"source": result['url']}) for result in res['results']]
    log_success(
        f"TavilyCrawl: Successfully crawled {len(all_docs)} URLs from documentation site"
    )


    # Split documents into chunks
    # RAG vs long context model, Is RAG dead
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlaps",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks {len(all_docs)} documents"
    )

    # Process documents asynchronously
    await index_documents_async(splitted_docs, batch_size=500)

    log_header("PIPELINE COMPLETE")
    log_success("Documentation ingestion pipeline finished successfully!")
    log_info("Summary:", Colors.BOLD)
    log_info(f"Documents extracted: {len(all_docs)}")
    log_info(f"Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())