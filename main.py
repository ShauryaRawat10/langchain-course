from dotenv import load_dotenv


from langchain_core.prompts import PromptTemplate
# from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

from typing import List
# Import BaseModel and Field Class
from pydantic import BaseModel, Field

load_dotenv()

# Class Source is inheritred by Pydantic Class BaseModel
class Source(BaseModel):
    """ Schema for a source used by the agent"""
    url:str= Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer:str=Field(description="The agent's answer to the query")
    sources:List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

# tavily = TavilyClient()

def langchain_course_basics():

    information = """
    Elon Reeve Musk (/ˈiːlɒn/ EE-lon; born June 28, 1971) is a businessman and former public official known for his leadership of Tesla and SpaceX. Musk has been the wealthiest person in the world since 2025 and became the first person with a net worth exceeding US$1 trillion in June 2026, Forbes estimates his net worth to be US$1.1 trillion.

    Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated in 1989 to Canada; he has Canadian citizenship since his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California to pursue business ventures. In 1995, Musk co-founded the software company Zip2. Following its sale in 1999, he co-founded X.com, an online payment company that later merged to form PayPal, which was acquired by eBay in 2002. Musk also became an American citizen in 2002.

    In 2002, Musk founded the space technology company SpaceX, becoming its CEO and chief engineer; the company has since led innovations in reusable rockets and commercial spaceflight. Musk joined the automaker Tesla as an early investor in 2004 and became its CEO and product architect in 2008; it has since become a leader in electric vehicles. In 2015, he co-founded OpenAI to advance artificial intelligence (AI) research, but later left; growing discontent with the organization's direction and leadership in the AI boom in the 2020s led him to establish xAI, which became a subsidiary of SpaceX in 2026. In 2022, he acquired the social network Twitter, implementing significant changes, and rebranding it as X in 2023. His other businesses include the neurotechnology company Neuralink, which he co-founded in 2016, and the tunneling company The Boring Company, which he founded in 2017. In November 2025, Tesla approved a pay package worth $1 trillion for Musk, which he is to receive over 10 years if he meets specific goals.
    """

    summary_template = """
    Given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting fact about them
    """

    summary_prompt_template= PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )

    # 0 temperature good for determinstic, factual and summarization and 1 is good for poetry and creativity
    llm= ChatOpenAI(temperature=0, model="gpt-5")
    # llm = ChatOllama(temperature=0, model="gemma3:270m")

    # Langchain Expression language to chain together the components
    # Runnable chain - Runnable interface
    chain = summary_prompt_template | llm

    response=chain.invoke(input={"information": information})
    print(response.content)


@tool 
def search(query: str) -> str:
    """
    Tool that serached over internet
    Args:
        query: The query to serach for
    Returns:
        The search results
    """
    print(f"Searching for: {query}")
    # return "Tokyo Weather is Sunny"
    return tavily.search(query=query)


llm = ChatOpenAI(model="gpt-5")
tools= [TavilySearch()]
agent=create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    result=agent.invoke({"messages":HumanMessage(content="Search for 3 job postings for an ai angineer in india") })
    print(result)

if __name__ == "__main__":
    main()
