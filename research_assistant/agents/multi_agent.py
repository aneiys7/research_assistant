"""
Multi-Agent Research System

Implements 3 specialized agents:
1. PlannerAgent    - breaks the research question into a structured plan
2. KnowledgeAgent  - retrieves information from local docs + web
3. SynthesisAgent  - synthesizes all findings into a final answer

Each agent uses LangChain with OpenAI GPT-4o-mini.
LangGraph orchestrates the workflow with state-based routing.
"""

import os
import json
from typing import TypedDict, Annotated, Optional
from datetime import datetime

# LangGraph imports
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

# LangChain imports
try:
    from langchain_openai import ChatOpenAI
    from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
    from langchain.schema import HumanMessage, AIMessage, SystemMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False


# Agent State (LangGraph) 

class ResearchState(TypedDict):
    """State passed between agents in the LangGraph workflow."""
    query: str
    plan: Optional[str]
    local_knowledge: Optional[str]
    web_results: Optional[str]
    news_results: Optional[str]
    academic_results: Optional[str]
    wikipedia_summary: Optional[str]
    final_answer: Optional[str]
    sources: list
    error: Optional[str]
    step: str
    messages: list


# Base Agent

class BaseAgent:
    def __init__(self, name: str, api_key: str, model: str = "gpt-4o-mini"):
        self.name = name
        self.api_key = api_key
        self.model = model
        self.llm = None
        self._init_llm()

    def _init_llm(self):
        if not LANGCHAIN_AVAILABLE:
            return
        if not self.api_key or "your-openai" in self.api_key:
            return
        try:
            self.llm = ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                temperature=0.3,
                max_tokens=1500
            )
        except Exception as e:
            print(f"[{self.name}] LLM init failed: {e}")

    def is_available(self) -> bool:
        return self.llm is not None


# Agent 1: Planner Agent

class PlannerAgent(BaseAgent):
    """
    Breaks down the research query into a structured research plan.
    Identifies key subtopics, relevant sources, and search strategies.
    """

    def __init__(self, api_key: str):
        super().__init__("PlannerAgent", api_key)
        self.system_prompt = """You are an expert Research Planner. 
Your job is to analyze a research question and create a structured research plan.

Given a research query, provide:
1. A clear problem decomposition (3-5 key aspects to investigate)
2. Recommended information sources (local docs, web, news, academic papers, Wikipedia)
3. Key search terms to use
4. Expected challenges or ambiguities

Be concise and structured. Use markdown formatting."""

    def plan(self, query: str, context: str = "") -> str:
        if not self.is_available():
            return self._fallback_plan(query)

        try:
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=f"Research Query: {query}\n\nContext from previous sessions: {context or 'None'}")
            ]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return self._fallback_plan(query) + f"\n\n*(Note: AI planning unavailable: {e})*"

    def _fallback_plan(self, query: str) -> str:
        return f"""## Research Plan: {query}

**Problem Decomposition:**
1. Define core concepts related to "{query}"
2. Investigate historical context and background
3. Analyze current state and recent developments
4. Identify key stakeholders and perspectives
5. Explore practical applications and implications

**Information Sources to Use:**
- Local knowledge base (AI fundamentals, research methodology)
- Wikipedia for background/definitions
- Web search (Tavily) for current information
- News API for recent coverage
- Semantic Scholar for academic papers

**Key Search Terms:**
- "{query}" (exact)
- Related technical terms
- Recent year qualifiers (2024, 2025)

**Expected Challenges:**
- Information may be rapidly evolving
- Multiple competing perspectives may exist
- Primary sources may require technical expertise"""


# Agent 2: Knowledge Retrieval Agent 

class KnowledgeAgent(BaseAgent):
    """
    Retrieves and synthesizes knowledge from multiple sources:
    - Local vector database (RAG)
    - Web search
    - News
    - Academic papers
    - Wikipedia
    """

    def __init__(self, api_key: str):
        super().__init__("KnowledgeAgent", api_key)
        self.system_prompt = """You are a Knowledge Retrieval Specialist.
Your job is to synthesize information from multiple sources into a coherent knowledge summary.

Given raw search results from different sources, extract the most relevant and accurate information.
Highlight agreements and contradictions between sources.
Always cite which source each piece of information comes from."""

    def synthesize_retrieved(self, query: str, local_docs: str, web_results: str,
                              wikipedia: str, news: str, academic: str) -> str:
        if not self.is_available():
            return self._fallback_synthesis(query, local_docs, web_results, wikipedia)

        try:
            content = f"""Research Query: {query}

=== LOCAL KNOWLEDGE BASE ===
{local_docs or 'No relevant local documents found.'}

=== WEB SEARCH RESULTS ===
{web_results or 'No web results.'}

=== WIKIPEDIA ===
{wikipedia or 'No Wikipedia entry found.'}

=== NEWS ARTICLES ===
{news or 'No recent news.'}

=== ACADEMIC PAPERS ===
{academic or 'No academic papers found.'}

Please synthesize this into a comprehensive knowledge summary, noting the most important facts and any contradictions between sources."""

            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=content)
            ]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return self._fallback_synthesis(query, local_docs, web_results, wikipedia)

    def _fallback_synthesis(self, query: str, local: str, web: str, wiki: str) -> str:
        parts = []
        if local:
            parts.append(f"**From Local Knowledge Base:**\n{local[:500]}")
        if wiki:
            parts.append(f"**From Wikipedia:**\n{wiki[:500]}")
        if web:
            parts.append(f"**From Web Search:**\n{web[:500]}")
        return "\n\n".join(parts) if parts else f"No specific information found for: {query}"


# Agent 3: Synthesis/Response Agent 

class SynthesisAgent(BaseAgent):
    """
    Takes the research plan and all gathered knowledge and produces
    a final, well-structured research report for the user.
    Maintains conversational memory for follow-up questions.
    """

    def __init__(self, api_key: str):
        super().__init__("SynthesisAgent", api_key)

        # Memory Strategy 1: ConversationBufferMemory (required)
        self.buffer_memory = None
        # Memory Strategy 2: ConversationSummaryMemory (additional)
        self.summary_memory = None

        self._init_memories()

        self.system_prompt = """You are an expert Research Synthesizer and Report Writer.
Your role is to take a research plan, gathered knowledge, and produce a clear, comprehensive,
well-structured final response for the user.



 """

    def _init_memories(self):
        if not LANGCHAIN_AVAILABLE or not self.is_available():
            return
        try:
            # Strategy 1: Buffer Memory - stores full conversation
            self.buffer_memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                max_token_limit=2000
            )
            # Strategy 2: Summary Memory - stores compressed summary
            self.summary_memory = ConversationSummaryMemory(
                llm=self.llm,
                memory_key="summary",
                max_token_limit=500
            )
        except Exception as e:
            print(f"[SynthesisAgent] Memory init failed: {e}")

    def synthesize(self, query: str, plan: str, knowledge: str,
                   chat_history: list = None) -> str:
        if not self.is_available():
            return self._fallback_answer(query, knowledge)

        try:
            # Build conversation history for context
            history_text = ""
            if chat_history:
                recent = chat_history[-6:]  # Last 3 exchanges
                for msg in recent:
                    role = msg.get("role", "")
                    content = msg.get("content", "")[:300]
                    history_text += f"{role.upper()}: {content}\n"

            prompt = f"""Previous Conversation:
{history_text or 'This is the first question.'}

---
Current Research Query: {query}

Research Plan:
{plan or 'Direct research question.'}

Gathered Knowledge:
{knowledge}

---
Please write a comprehensive, well-structured research report that answers the query.
Include relevant facts, context, multiple perspectives where applicable, and practical takeaways."""

            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=prompt)
            ]
            response = self.llm.invoke(messages)

            # Save to memory
            if self.buffer_memory:
                try:
                    self.buffer_memory.save_context(
                        {"input": query},
                        {"output": response.content[:500]}
                    )
                except:
                    pass

            return response.content

        except Exception as e:
            return self._fallback_answer(query, knowledge) + f"\n\n*(AI synthesis error: {e})*"

    def _fallback_answer(self, query: str, knowledge: str) -> str:
        return f"""## Research Results: {query}

{knowledge or 'No information was retrieved for this query.'}

---
*Note: Full AI synthesis requires a valid OpenAI API key. The above shows raw retrieved data.*"""


# LangGraph Workflow 

def build_research_graph(planner: PlannerAgent, knowledge: KnowledgeAgent,
                          synthesis: SynthesisAgent, tools: dict):
    """
    Build the LangGraph state machine for the research workflow.

    Graph:
    START → planner → knowledge_retrieval → synthesis → END
                         ↓
                   (branches for web/news/academic)
    """
    if not LANGGRAPH_AVAILABLE:
        return None

    # Node functions

    def planner_node(state: ResearchState) -> ResearchState:
        """Step 1: Create a research plan."""
        plan = planner.plan(state["query"])
        return {**state, "plan": plan, "step": "planning_complete"}

    def retrieval_node(state: ResearchState) -> ResearchState:
        """Step 2: Retrieve information from all sources."""
        query = state["query"]
        sources = []

        # Local RAG retrieval
        local_text = ""
        rag = tools.get("rag")
        if rag:
            try:
                retriever, vectorstore, _ = rag
                docs = retriever.get_relevant_documents(query)
                local_text = "\n\n".join([d.page_content for d in docs[:3]])
                sources.append({"type": "local_rag", "count": len(docs)})
            except:
                pass

        # Fallback keyword retrieval
        if not local_text:
            from agents.rag_pipeline import simple_keyword_retrieval
            kw_results = simple_keyword_retrieval(query, tools.get("data_dir", "./data"))
            if kw_results:
                local_text = "\n\n".join([r["content"] for r in kw_results])
                sources.append({"type": "keyword_search", "count": len(kw_results)})

        # Web search
        web_text = ""
        try:
            from tools.external_apis import tavily_search
            web_data = tavily_search(query, max_results=3)
            if web_data.get("results"):
                web_text = "\n\n".join([
                    f"**{r['title']}**\n{r['content'][:400]}"
                    for r in web_data["results"]
                ])
                sources.append({"type": "web_search", "status": web_data.get("status")})
        except Exception as e:
            web_text = f"Web search unavailable: {e}"

        # News
        news_text = ""
        try:
            from tools.external_apis import fetch_news
            news_data = fetch_news(query, page_size=3)
            if news_data.get("articles"):
                news_text = "\n\n".join([
                    f"**{a['title']}** ({a['source']})\n{a['description']}"
                    for a in news_data["articles"]
                ])
                sources.append({"type": "news", "status": news_data.get("status")})
        except Exception as e:
            news_text = f"News unavailable: {e}"

        # Wikipedia
        wiki_text = ""
        try:
            from tools.external_apis import wikipedia_search
            wiki_data = wikipedia_search(query)
            if wiki_data.get("summary"):
                wiki_text = f"**{wiki_data.get('title', '')}**\n{wiki_data['summary'][:600]}"
                if wiki_data.get("url"):
                    wiki_text += f"\n[Read more]({wiki_data['url']})"
                sources.append({"type": "wikipedia"})
        except Exception as e:
            wiki_text = f"Wikipedia unavailable: {e}"

        # Academic papers
        academic_text = ""
        try:
            from tools.external_apis import semantic_scholar_search
            academic_data = semantic_scholar_search(query, limit=3)
            if academic_data.get("papers"):
                academic_text = "\n\n".join([
                    f"**{p['title']}** ({p['year']})\nAuthors: {', '.join(p['authors'])}\n{p['abstract']}"
                    for p in academic_data["papers"]
                ])
                sources.append({"type": "academic", "count": len(academic_data["papers"])})
        except Exception as e:
            academic_text = f"Academic search unavailable: {e}"

        return {
            **state,
            "local_knowledge": local_text,
            "web_results": web_text,
            "news_results": news_text,
            "wikipedia_summary": wiki_text,
            "academic_results": academic_text,
            "sources": sources,
            "step": "retrieval_complete"
        }

    def synthesis_node(state: ResearchState) -> ResearchState:
        """Step 3: Synthesize all gathered info."""
        # First, knowledge agent combines retrieved data
        combined_knowledge = knowledge.synthesize_retrieved(
            query=state["query"],
            local_docs=state.get("local_knowledge", ""),
            web_results=state.get("web_results", ""),
            wikipedia=state.get("wikipedia_summary", ""),
            news=state.get("news_results", ""),
            academic=state.get("academic_results", "")
        )

        # Then, synthesis agent writes the final answer
        final = synthesis.synthesize(
            query=state["query"],
            plan=state.get("plan", ""),
            knowledge=combined_knowledge,
            chat_history=state.get("messages", [])
        )

        return {**state, "final_answer": final, "step": "complete"}

    #  Build the graph
    try:
        workflow = StateGraph(ResearchState)
        workflow.add_node("planner", planner_node)
        workflow.add_node("retrieval", retrieval_node)
        workflow.add_node("synthesis", synthesis_node)

        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "retrieval")
        workflow.add_edge("retrieval", "synthesis")
        workflow.add_edge("synthesis", END)

        return workflow.compile()
    except Exception as e:
        print(f"LangGraph build failed: {e}")
        return None


# Fallback Pipeline (no LangGraph) 

def run_fallback_pipeline(query: str, planner: PlannerAgent, knowledge: KnowledgeAgent,
                           synthesis: SynthesisAgent, tools: dict,
                           chat_history: list = None) -> dict:
    """
    Runs the same 3-agent pipeline sequentially without LangGraph.
    Used as fallback when langgraph is not installed.
    """
    # Step 1: Plan
    plan = planner.plan(query)

    # Step 2: Retrieve
    from tools.external_apis import tavily_search, fetch_news, wikipedia_search, semantic_scholar_search
    from agents.rag_pipeline import simple_keyword_retrieval

    local_text = ""
    rag = tools.get("rag")
    if rag:
        try:
            retriever, _, _ = rag
            docs = retriever.get_relevant_documents(query)
            local_text = "\n\n".join([d.page_content for d in docs[:3]])
        except:
            pass
    if not local_text:
        kw = simple_keyword_retrieval(query, tools.get("data_dir", "./data"))
        local_text = "\n\n".join([r["content"] for r in kw])

    web_data = tavily_search(query)
    web_text = "\n\n".join([f"**{r['title']}**\n{r['content'][:400]}" for r in web_data.get("results", [])])

    news_data = fetch_news(query)
    news_text = "\n\n".join([f"**{a['title']}**\n{a['description']}" for a in news_data.get("articles", [])])

    wiki_data = wikipedia_search(query)
    wiki_text = f"**{wiki_data.get('title', '')}**\n{wiki_data.get('summary', '')[:600]}"

    academic_data = semantic_scholar_search(query)
    academic_text = "\n\n".join([
        f"**{p['title']}** ({p['year']})\n{p['abstract']}"
        for p in academic_data.get("papers", [])
    ])

    # Step 3: Knowledge synthesis
    combined = knowledge.synthesize_retrieved(query, local_text, web_text, wiki_text, news_text, academic_text)

    # Step 4: Final synthesis
    final = synthesis.synthesize(query, plan, combined, chat_history)

    return {
        "query": query,
        "plan": plan,
        "local_knowledge": local_text,
        "web_results": web_text,
        "news_results": news_text,
        "wikipedia_summary": wiki_text,
        "academic_results": academic_text,
        "final_answer": final,
        "sources": ["local_rag", "web_search", "news", "wikipedia", "academic"]
    }
