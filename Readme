# RAG Chatbot 🤖

A conversational AI assistant with real-time web search, long-term memory, and session management — built with LangGraph and FastAPI.

🔗 **Live Demo:** [rag-chatbot-production-016c.up.railway.app](https://rag-chatbot-production-016c.up.railway.app)

---

## Features

- 🔍 Real-time web search via Google Serper
- 📚 Wikipedia and Arxiv research paper search
- 🧠 Long-term memory using vector embeddings (remembers facts across sessions)
- 💬 Session-based short-term memory
- ⚡ Streaming responses (token by token like ChatGPT)
- 🗂️ Multiple chat sessions with sidebar navigation

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Groq (openai/gpt-oss-20b) |
| Agent Framework | LangGraph |
| Memory (short-term) | LangGraph InMemorySaver |
| Memory (long-term) | Chroma + Jina Embeddings |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Railway |

---

## Run Locally

```bash
# Clone the repo
git clone https://github.com/Irfan-gitt/Rag-Chatbot
cd rag-chatbot

# Install dependencies
pip install -r requirements.txt

# Add your API keys
cp .env.example .env
# fill in your keys in .env

# Start the server
uvicorn main:app --reload
```

Then open `http://localhost:8000` in your browser.

---

## Environment Variables

```
GROQ_API_KEY =
SERPER_API_KEY =
JINA_API_KEY =
```

---

