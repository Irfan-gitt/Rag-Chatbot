from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uuid
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from langchain_community.embeddings import JinaEmbeddings
import requests
from pydantic import BaseModel
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from typing import Annotated
from typing_extensions import TypedDict
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_core.documents import Document
from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
load_dotenv()


llm = ChatGroq(model="openai/gpt-oss-20b", streaming=True)


# Tools Wrappers
arxiv_wrapper = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=300)
arxiv_tool = ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMethod(BaseModel):
    user_id: str
    session_id: str
    query: str


embedding = JinaEmbeddings(model_name="jina-embeddings-v3")

vector_db = Chroma(
    persist_directory="./memory_db",
    embedding_function=embedding,
)


def retrieve_long_term_memory(query: str, user_id) -> str:
    """
    SHORT-TERM memory  →  handled automatically by InMemorySaver (in-session history)
    LONG-TERM memory   →  this function: pulls relevant chunks from the vector DB
    """
    print("[memory] retrieving long-term memory...")
    results = vector_db.similarity_search(
        query=query,
        k=3,
        filter={
            "user_id": user_id
        }
    )
    return "\n".join(doc.page_content for doc in results) if results else ""


def save_to_long_term_memory(text: str, user_id: str) -> None:
    """Embed and persist extracted facts so future sessions can retrieve them."""
    doc = Document(
        page_content=text,
        metadata={
            "source": "extracted_memory",
            "id": str(uuid.uuid4()),
            "user_id": user_id
        })
    vector_db.add_documents([doc])
    print("[memory] ✓ Facts saved to long-term memory.")


@tool
def search_agent(query):
    """Search Google for new latest informations."""
    print("called search_tool")
    search = GoogleSerperAPIWrapper()
    final = search.run(query)

    return final


@tool
def wikipedia_tool(query: str):
    """Search Wikipedia."""
    try:
        print("called wikipedia_tool")
        return wiki_tool.run(query)
    except Exception as e:
        return f"Wikipedia search failed: {e}"


@tool
def research_papers_tool(query):
    """Get details of all kind of research papers nad there contents """
    print("called research_paper_tool")
    search = arxiv_tool
    final = search.run(query)

    return final


tools = [wikipedia_tool, search_agent, research_papers_tool]


# Langgraph


class State(TypedDict):
    # can add extra things lik add messages using anotated
    messages: Annotated[list, add_messages]


graph_builder = StateGraph(State)


llm_with_tools = llm.bind_tools(tools=tools)


def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


graph_builder.add_node("chatbot", chatbot)
tool_node = ToolNode(tools=tools)
graph_builder.add_node("tools", tool_node)


graph_builder.add_edge(START, "chatbot")

graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition)

graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge("chatbot", END)

session_memory = InMemorySaver()
graph = graph_builder.compile(checkpointer=session_memory)


# ── Memory extraction chain ───────────────────────────────────────────────────
extract_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a memory extraction assistant.
 
Extract only long-term facts worth remembering from this conversation.
 
Examples:
- User is building TARZ.
- User prefers Python.
- User lives in Kerala.
 
Ignore temporary or trivial exchanges.
If there is nothing worth remembering, reply ONLY with: NONE""",
    ),
    # key must match the placeholder name
    ("human", "{long_term_convo}"),
])
memory_extractor = extract_prompt | llm


def save_session_memory(session_id: str, user_id: str) -> None:
    """Extract and persist durable facts once the streamed reply has finished."""
    config = {"configurable": {"thread_id": session_id}}
    snapshot = graph.get_state(config)
    messages = snapshot.values.get("messages", [])

    lines = []
    for message in messages:
        content = message.content if isinstance(
            message.content, str) else str(message.content)
        lines.append(f"{type(message).__name__}: {content}")

    if not lines:
        return

    memory_response = memory_extractor.invoke(
        {"long_term_convo": "\n".join(lines)})
    extracted_memory = memory_response.content.strip()

    if extracted_memory and extracted_memory.upper() != "NONE":
        save_to_long_term_memory(extracted_memory, user_id)
        print(
            f"\n[memory] Facts saved for future sessions:\n{extracted_memory}")
    else:
        print("\n[memory] No new facts to save.")


# Main request handler


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")


@app.post("/chat")
async def fastApi(state: ChatMethod, background_tasks: BackgroundTasks):
    long_term_memory = retrieve_long_term_memory(state.query, state.user_id)
    user_message = (
        f"[Relevant memory from past sessions:\n{long_term_memory}]\n\nUser query: {state.query}"
        if long_term_memory else state.query
    )

    print("Assistant: ", end="", flush=True)
    config = {
        "configurable": {
            "thread_id": state.session_id
        }
    }

    async def streaming_response():
        async for chunk, metadata in graph.astream(
            {"messages": [("user", user_message)]},
            config=config,
            stream_mode="messages",
        ):
            if (
                metadata.get("langgraph_node") == "chatbot"
                and hasattr(chunk, "content")
                and isinstance(chunk.content, str)
                and chunk.content
            ):
                yield chunk.content

    # This runs only after the response has been fully sent, so saving a memory
    # cannot keep the client in its streaming/locked state or delay a reply.
    background_tasks.add_task(
        save_session_memory, state.session_id, state.user_id)
    return StreamingResponse(
        streaming_response(),
        media_type="text/plain",
        background=background_tasks,
    )
