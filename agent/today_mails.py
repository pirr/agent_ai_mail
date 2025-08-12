from langchain_core.tools import StructuredTool
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from imap_tools import MailBox, AND
import datetime, os, json

# Email connection
IMAP_HOST = os.getenv("IMAP_HOST", "")
IMAP_USER = os.getenv("IMAP_USER", "")
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD", "")
IMAP_FOLDER = "INBOX"

def connect():
    mb = MailBox(IMAP_HOST)
    mb.login(IMAP_USER, IMAP_PASSWORD, initial_folder=IMAP_FOLDER)
    return mb

# Tools
def get_today() -> str:
    """Get today's date in %Y-%m-%d format."""
    return datetime.date.today().isoformat()

def list_unread_emails():
    """Return all unread emails as JSON."""
    with connect() as mb:
        unread = list(mb.fetch(criteria=AND(seen=False), headers_only=True, mark_seen=False))
    return json.dumps([
        {"uid": mail.uid, "date": mail.date.strftime("%Y-%m-%d")}
        for mail in unread
    ])


tools = [
    StructuredTool.from_function(get_today),
    StructuredTool.from_function(list_unread_emails),
]

# Strong system instruction
SYSTEM_PROMPT = """
You are an email assistant with access to these tools:
- get_today(): returns today's date
- list_unread_emails(): returns unread emails

When the user asks about today's emails:
1. Call get_today()
2. Call list_unread_emails()
3. Filter emails internally where 'date' starts with today's date
4. Reply with only those emails or "No emails for today"
"""

# LLM with tool binding
llm = init_chat_model("qwen3:8b", model_provider="ollama").bind_tools(tools)

from langgraph.prebuilt import ToolNode
tool_node = ToolNode(tools)

# Nodes
def llm_node(state):
    return {"messages": state["messages"] + [llm.invoke(state["messages"])]}

def router(state):
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"

# Graph
builder = StateGraph(dict)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node.invoke)
builder.add_edge(START, "llm")
builder.add_edge("tools", "llm")
builder.add_conditional_edges("llm", router, {"tools": "tools", "end": END})
graph = builder.compile()

# Test run
result = graph.invoke({
    "messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Summarize me today's emails"}
    ]
})
print(result["messages"][-1].content)
