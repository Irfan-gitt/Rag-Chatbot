from langchain_community.embeddings import JinaEmbeddings
import requests
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b", )


loader = PyPDFLoader("nasa-hubble-focus-dark-universe-2024-apr-v2.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splitted_docs = splitter.split_documents(docs)


embedding = JinaEmbeddings(
    model_name="jina-embeddings-v3"
)

vector_db = Chroma.from_documents(documents=splitted_docs, embedding=embedding)


@tool
def retrive_agent(query):
    """Retrieve documents relevant to a query from the knowledge base."""
    print("called retirve_tool")
    docs = vector_db.similarity_search(query=query, k=3)
    context = ""

    for doc in docs:
        context = doc.page_content + "\n\n"

    return context


@tool
def search_agent(query):
    """Search Google for new latest informations."""
    print("called search_tool")
    search = GoogleSerperAPIWrapper()
    final = search.run(query)

    return final


@tool
def get_weather() -> str:
    """Get the current weather."""
    print("wether_tool")

    url = (
        "https://api.open-meteo.com/v1/forecast"
        "?latitude=8.5241"
        "&longitude=76.9366"
        "&current=temperature_2m,weather_code"
    )

    try:
        response = requests.get(url, timeout=10)
        data = response.json()

        temp = data["current"]["temperature_2m"]
        code = data["current"]["weather_code"]

        return f"Current temperature is {temp}°C. Weather code: {code}."

    except Exception as e:
        return f"Failed to fetch weather: {e}"


system_prompt = """You are a helpful AI assistant.

You have access to multiple tools that help you answer user requests. Before answering, determine whether a tool is needed.

Guidelines:

* Use the most appropriate tool for the user's request.
* Use the `retrieve_context` tool whenever the user asks about information that may be contained in the uploaded document or knowledge base.
* Use other available tools whenever they are better suited to the task.
* If multiple tools are needed, use them in the most logical order.
* Base your final answer on the information returned by the tools.
* If the available tools do not provide enough information, clearly state that you do not know rather than making up an answer.
* Be concise, accurate, and helpful.
* Do not mention internal tool names unless the user specifically asks about them.
"""

memory = InMemorySaver()

agents = create_agent(
    model=llm,
    tools=[retrive_agent, search_agent, get_weather],
    system_prompt=system_prompt,
    checkpointer=memory
)

while True:
    query = input("User: ")

    res = agents.invoke({"messages": [{"role": "user", "content": query}]},
                        {"configurable": {"thread_id": 1}})

    result = res["messages"][-1].content

    print("AI:", result)
