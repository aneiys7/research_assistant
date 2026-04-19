import streamlit as st
import os
import requests
import openai
import sqlite3
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

OPENAI_KEY  = os.getenv("OPENAI_API_KEY", "")
TAVILY_KEY  = os.getenv("TAVILY_API_KEY", "")
NEWS_KEY    = os.getenv("NEWS_API_KEY", "")

if "history" not in st.session_state:
    st.session_state.history = []

def mcp_save_file(query, answer):
    os.makedirs("results", exist_ok=True)
    filename = f"results/{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w") as f:
        f.write(f"QUERY: {query}\n\nANSWER:\n{answer}")

def mcp_list_files():
    os.makedirs("results", exist_ok=True)
    return os.listdir("results")

def db_setup():
    conn = sqlite3.connect("research.db")
    conn.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, query TEXT, answer TEXT, date TEXT)")
    conn.commit()
    conn.close()

def db_save(query, answer):
    conn = sqlite3.connect("research.db")
    conn.execute("INSERT INTO notes (query, answer, date) VALUES (?, ?, ?)",
                 (query, answer, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()

def db_get_all():
    conn = sqlite3.connect("research.db")
    rows = conn.execute("SELECT query, answer, date FROM notes ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    return rows

db_setup()

def search_web(query):
    if not TAVILY_KEY:
        return "No Tavily key - web search skipped."
    try:
        r = requests.post("https://api.tavily.com/search", json={
            "api_key": TAVILY_KEY, "query": query, "max_results": 3
        }, timeout=10)
        results = r.json().get("results", [])
        return "\n".join([x["content"] for x in results])
    except:
        return "Web search failed."

def get_news(topic):
    if not NEWS_KEY:
        return "No News API key - news skipped."
    try:
        r = requests.get(
            f"https://newsapi.org/v2/everything?q={topic}&pageSize=3&apiKey={NEWS_KEY}",
            timeout=10)
        articles = r.json().get("articles", [])
        return "\n".join([a["title"] + " - " + (a["description"] or "") for a in articles])
    except:
        return "News fetch failed."

def get_wikipedia(topic):
    try:
        r = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ', '_')}",
            timeout=10)
        return r.json().get("extract", "No Wikipedia summary found.")
    except:
        return "Wikipedia unavailable."

def get_papers(topic):
    try:
        r = requests.get(
            f"https://api.semanticscholar.org/graph/v1/paper/search?query={topic}&limit=3&fields=title,year",
            timeout=10)
        papers = r.json().get("data", [])
        return "\n".join([f"{p['title']} ({p.get('year','')})" for p in papers])
    except:
        return "Academic search unavailable."

def search_local_files(topic):
    os.makedirs("data", exist_ok=True)
    matches = []
    for filename in os.listdir("data"):
        if filename.endswith(".txt") or filename.endswith(".md"):
            try:
                text = open(f"data/{filename}").read()
                for line in text.split("\n"):
                    if topic.lower() in line.lower() and len(line.strip()) > 30:
                        matches.append(f"[{filename}]: {line.strip()}")
            except:
                pass
    return "\n".join(matches[:5]) if matches else "No local documents found."

def agent_planner(query):
    return f"""Research Plan for: "{query}"
1. Search local knowledge base (RAG)
2. Search the web (Tavily API)
3. Get latest news (News API)
4. Get Wikipedia background (Wikipedia API)
5. Find academic papers (Semantic Scholar API)
6. Combine all info and write final answer (OpenAI)"""

def agent_knowledge(query):
    st.write("📁 Searching local files...")
    local  = search_local_files(query)
    st.write("🌐 Searching the web...")
    web    = search_web(query)
    st.write("📰 Getting news...")
    news   = get_news(query)
    st.write("📖 Checking Wikipedia...")
    wiki   = get_wikipedia(query)
    st.write("🎓 Finding academic papers...")
    papers = get_papers(query)
    return f"""LOCAL KNOWLEDGE BASE:\n{local}\n\nWEB SEARCH:\n{web}\n\nNEWS:\n{news}\n\nWIKIPEDIA:\n{wiki}\n\nACADEMIC PAPERS:\n{papers}"""

def agent_synthesis(query, all_info, chat_history):
    if not OPENAI_KEY:
        return "No OpenAI API key. Please add OPENAI_API_KEY to your .env file."
    memory = ""
    for msg in chat_history[-4:]:
        memory += f"{msg['role'].upper()}: {msg['content'][:200]}\n"
    prompt = f"""You are a helpful research assistant.

Previous conversation:
{memory}

User question: {query}

Gathered information:
{all_info}

Write a clear, well-structured answer using the information above. Mention sources."""
    client = openai.OpenAI(api_key=OPENAI_KEY)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# ============================================================
# UI
# ============================================================

st.set_page_config(page_title="Research AI", page_icon="🔬", layout="wide")
st.title("🔬 Multi-Agent Research Assistant")
st.caption("Bootcamp Capstone | 3 Agents · 2 MCP Servers · 4 APIs · RAG · Memory")

st.sidebar.title("System Info")
st.sidebar.markdown("**3 Agents:**")
st.sidebar.write("✅ Agent 1: Planner")
st.sidebar.write("✅ Agent 2: Knowledge Gatherer")
st.sidebar.write("✅ Agent 3: Synthesis (OpenAI)")
st.sidebar.markdown("---")
st.sidebar.markdown("**2 MCP Servers:**")
st.sidebar.write("✅ Filesystem MCP (saves .txt files)")
st.sidebar.write("✅ Database MCP (SQLite)")
st.sidebar.markdown("---")
st.sidebar.markdown("**4 External APIs:**")
st.sidebar.write("✅ Tavily (web search)")
st.sidebar.write("✅ News API")
st.sidebar.write("✅ Wikipedia (free)")
st.sidebar.write("✅ Semantic Scholar (free)")
st.sidebar.markdown("---")
st.sidebar.markdown("**Memory:**")
st.sidebar.write("✅ Buffer Memory (chat history)")
st.sidebar.write("✅ Database Memory (SQLite)")
st.sidebar.markdown("---")
st.sidebar.info(f"Total queries: {len(st.session_state.history)}")

query = st.text_input("🔍 What do you want to research?",
                       placeholder="e.g. artificial intelligence, climate change, quantum computing")

if st.button("🚀 Research", type="primary") and query:
    with st.spinner("Agents are working..."):

        st.subheader("📋 Agent 1: Research Plan")
        plan = agent_planner(query)
        st.code(plan)

        st.subheader("📚 Agent 2: Gathering Information")
        all_info = agent_knowledge(query)
        with st.expander("See all gathered information"):
            st.text(all_info)

        st.subheader("🤖 Agent 3: Final Answer")
        answer = agent_synthesis(query, all_info, st.session_state.history)
        st.write(answer)

        mcp_save_file(query, answer)
        st.success("💾 Saved to file (Filesystem MCP)")

        db_save(query, answer)
        st.success("🗄️ Saved to database (Database MCP)")

        st.session_state.history.append({"role": "user", "content": query})
        st.session_state.history.append({"role": "assistant", "content": answer})

if st.session_state.history:
    st.markdown("---")
    st.subheader("💬 Conversation History (Memory)")
    for msg in reversed(st.session_state.history):
        if msg["role"] == "user":
            st.markdown(f"**👤 You:** {msg['content']}")
        else:
            st.markdown(f"**🤖 AI:** {msg['content'][:300]}...")
        st.markdown("---")

with st.expander("📁 MCP Filesystem - Saved Research Files"):
    files = mcp_list_files()
    if files:
        for f in files:
            st.write(f"📄 {f}")
    else:
        st.write("No files saved yet.")

with st.expander("🗄️ MCP Database - Saved Records"):
    rows = db_get_all()
    if rows:
        for row in rows:
            st.write(f"**{row[2]}** — {row[0]}")
    else:
        st.write("No records yet.")

with st.expander("📂 Add to Local Knowledge Base (RAG)"):
    uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
    if uploaded:
        os.makedirs("data", exist_ok=True)
        with open(f"data/{uploaded.name}", "wb") as f:
            f.write(uploaded.getvalue())
        st.success(f"✅ {uploaded.name} added to knowledge base!")
