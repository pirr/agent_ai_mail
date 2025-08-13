import datetime
import os
import json
from typing import TypedDict

from dotenv import load_dotenv
from imap_tools import MailBox, AND

from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, SystemMessage


load_dotenv()

IMAP_HOST = os.getenv("IMAP_HOST", "")
IMAP_USER = os.getenv("IMAP_USER", "")
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD", "")
IMAP_FOLDER = "INBOX"

CHAT_MODEL = "qwen3:8b"

def connect():
    """Login to mailbox and return connection."""
    mb = MailBox(IMAP_HOST)
    mb.login(IMAP_USER, IMAP_PASSWORD, initial_folder=IMAP_FOLDER)
    return mb

def get_today() -> str:
    """Returns today's date in %Y-%m-%d format."""
    print("Get today")
    return datetime.date.today().isoformat()

def list_unread_emails():
    """Return JSON list of all unread messages with uid, date."""
    print("Get list_unread_emails")
    with connect() as mb:
        unread = list(mb.fetch(criteria=AND(seen=False), headers_only=True, mark_seen=False))
    return json.dumps([
        {"uid": mail.uid, "date": mail.date.strftime("%Y-%m-%d")}
        for mail in unread
    ])

# def list_unread_emails() -> str:
#     """Return JSON list of all unread messages with uid, subject, date, and sender."""
#     with connect() as mb:
#         unread = list(mb.fetch(criteria=AND(seen=False), headers_only=True, mark_seen=False))
#     return json.dumps([
#         {
#             "uid": mail.uid,
#             "date": mail.date.astimezone().strftime("%Y-%m-%d %H:%M"),
#             "subject": mail.subject,
#             "sender": mail.from_,
#         }
#         for mail in unread
#     ])

def summarize_email(uid: str) -> str:
    """Summarize email by IMAP UID."""

    print(f"Summarize email {uid}")
    with connect() as mb:
        mail = next(mb.fetch(AND(uid=uid), mark_seen=False), None)
        if not mail:
            return f"Could not summarize email with UID {uid}."
        prompt = (
            "Summarize this email concisely:\n\n"
            f"Subject: {mail.subject}\n"
            f"Sender: {mail.from_}\n"
            f"Date: {mail.date}\n\n"
            f"{mail.text or mail.html}"
        )
        return raw_llm.invoke(prompt).content

class EmptyInput(BaseModel):
    pass

class SummarizeEmailInput(BaseModel):
    uid: str

get_today_tool = StructuredTool.from_function(
    func=get_today,
    name="get_today",
    description="Returns today's date in YYYY-MM-DD format.",
    args_schema=EmptyInput,
)

list_unread_emails_tool = StructuredTool.from_function(
    func=list_unread_emails,
    name="list_unread_emails",
    description="Returns all unread emails as JSON list of uid, date, subject, sender.",
    args_schema=EmptyInput,
)

summarize_email_tool = StructuredTool.from_function(
    func=summarize_email,
    name="summarize_email",
    description="Summarizes email by IMAP UID.",
    args_schema=SummarizeEmailInput,
)


SYSTEM_PROMPT = """
You are an email assistant with access to these tools:
1. get_today() - get today's date.
2. list_unread_emails() - list all unread emails in JSON.
3. summarize_email(uid) - summarize a specific email.

Rules:
- If the user asks for today's emails, call get_today() then list_unread_emails().
- Always return function calls in JSON, never just text.
- Never explain how you'll use the tools, just call them.
"""

llm = init_chat_model(CHAT_MODEL, model_provider="ollama")
llm = llm.bind_tools([get_today_tool, list_unread_emails_tool, summarize_email_tool])

raw_llm = init_chat_model(CHAT_MODEL, model_provider="ollama")

class Message(TypedDict):
    role: str
    content: str

class ChatState(TypedDict):
    messages: list[Message]

def llm_node(state: ChatState) -> ChatState:
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

def router(state: ChatState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "end"

tool_node = ToolNode([get_today_tool, list_unread_emails_tool, summarize_email_tool])

def tools_node(state: ChatState) -> ChatState:
    result = tool_node.invoke(state)
    return {"messages": state["messages"] + result["messages"]}

builder = StateGraph(ChatState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "llm")
builder.add_edge("tools", "llm")
builder.add_conditional_edges("llm", router, {"tools": "tools", "end": END})

graph = builder.compile()

if __name__ == '__main__':
    # result = graph.invoke({
    #     "messages": [
    #         {"role": "system", "content": SYSTEM_PROMPT},
    #         {"role": "user", "content": "Show me today's emails"}
    #     ]
    # })
    # print(result['messages'][-1].content)
    
    state: ChatState = {'messages': []}

    print('Type instruction or "quit".\n')

    while True:
        user_message = input('> ')

        if user_message.lower() == 'quit':
            break

        # state['messages'].append(SystemMessage(content=SYSTEM_PROMPT))

        state['messages'].append(HumanMessage(content=user_message))

        state = graph.invoke(state)

        print(state['messages'][-1].content)

