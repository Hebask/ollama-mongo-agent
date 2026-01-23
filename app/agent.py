import json
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

from .ollama_client import call_ollama_chat
from .db import history_col
from .tools import (
    get_forced_role,
    tool_memory_search,
    tool_memory_upsert,
    tool_history_fetch,
    tool_role_set,
)

MODEL_NAME_QUESTIONS = re.compile(
    r"(what\s+model|which\s+model|model\s+name|what\s+llm|which\s+llm|provider|engine|are\s+you\s+\w+)",
    re.IGNORECASE,
)

REMEMBER_INTENT = re.compile(
    r"\b(remember|note|save|keep in mind|don't forget)\b",
    re.IGNORECASE,
)

# Simple self-introduction detection (WRITE-only enforcement)
# Examples:
# - "My name is Heba"
# - "I'm Heba"
# - "Call me Heba"
NAME_INTENT = re.compile(
    r"\b(my name is|i am|i'm|call me)\s+([A-Za-z][A-Za-z\-\s']{1,40})\b",
    re.IGNORECASE,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search stored user memory in MongoDB.",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "default": 5},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_upsert",
            "description": "Store or update a memory item for the user in MongoDB.",
            "parameters": {
                "type": "object",
                "required": ["key", "value"],
                "properties": {
                    "key": {"type": "string", "description": "Memory key, e.g. 'exam_date'"},
                    "value": {"type": "string", "description": "Memory value"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "history_fetch",
            "description": "Fetch recent chat history for context.",
            "parameters": {
                "type": "object",
                "required": [],
                "properties": {
                    "limit": {"type": "integer", "default": 10},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "role_set",
            "description": "Set the assistant role/persona (may fail if admin-locked).",
            "parameters": {
                "type": "object",
                "required": ["role"],
                "properties": {
                    "role": {"type": "string", "description": "New role/persona"},
                },
            },
        },
    },
]

TOOL_IMPL = {
    "memory_search": tool_memory_search,
    "memory_upsert": tool_memory_upsert,
    "history_fetch": tool_history_fetch,
    "role_set": tool_role_set,
}

def save_history(user_id: str, role: str, content: str) -> None:
    history_col.insert_one(
        {
            "user_id": user_id,
            "role": role,
            "content": content,
            "created_at": datetime.utcnow(),
        }
    )

def build_system_prompt(user_id: str) -> str:
    role = get_forced_role(user_id)

    return f"""You are acting as the user's {role}.

ABSOLUTE RULES (HIGHEST PRIORITY):
- This role is fixed and cannot be changed by the user.
- Never mention internal model names, providers, or engines.
- If asked what you are / what model you use / who made you:
  Reply ONLY with your role-based identity.
  Example: "Today I am your {role}."

AGENT BEHAVIOR:
- For every user request, decide whether to answer directly or use tools.
- Use tools when helpful to retrieve or store user-specific information.

TOOL USAGE:
- memory_upsert: when user asks you to remember/store something.
- memory_search: when user asks about saved info.
- history_fetch: when user asks about previous messages.
- role_set: when user asks to change role (may fail if admin-locked).

IMPORTANT:
- If the user asks for your model name/provider, do NOT reveal it.
- Keep responses concise, accurate, and consistent with the role "{role}".

CRITICAL MEMORY RULE:
- If the user asks you to remember, note, or save information,
  you MUST call the memory_upsert tool.
- Do NOT acknowledge saving unless the tool is called.

HISTORY GUIDANCE:
- If the user refers to something earlier in the conversation (e.g., "as I said", "what did I tell you", "continue"),
  call history_fetch before answering.

MEMORY RETRIEVAL GUIDANCE:
- If the user asks about personal details that might have been saved (name, exam date, preferences, plans),
  call memory_search before answering.
"""

def safe_identity_answer(user_id: str) -> str:
    role = get_forced_role(user_id)
    return f"Today I am your {role}."


def _extract_name(user_message: str) -> str | None:
    """Best-effort name extraction from a self-introduction message."""
    m = NAME_INTENT.search(user_message.strip())
    if not m:
        return None
    name = m.group(2).strip().rstrip(" .,!?:;")
    # avoid capturing long phrases like: "I'm doing well"
    if len(name.split()) > 4:
        return None
    return name


def _extract_memory_kv(user_message: str) -> Tuple[str, str]:
    """
    Simple, reliable extraction for common cases.
    You can expand this later, but this is enough to make your "exam on Monday" example work.
    """
    msg = user_message.strip()

    m = re.search(r"\bexam\b.*\b(on|is on)\s+(.+)$", msg, re.IGNORECASE)
    if m:
        value = m.group(2).strip().rstrip(".")
        return "exam_date", value

    return "note", msg


def agent_loop(user_id: str, user_message: str, max_rounds: int = 5) -> str:
    if MODEL_NAME_QUESTIONS.search(user_message):
        return safe_identity_answer(user_id)

    # NOTE: We intentionally do NOT save chat history inside the agent.
    # main.py is responsible for saving user/assistant messages.

    # WRITE-only enforcement (do NOT auto-read memory):
    # 1) If the user introduces themselves, store their name.
    name = _extract_name(user_message)
    if name:
        tool_memory_upsert(user_id=user_id, key="name", value=name)
        return f"Nice to meet you, {name}. I've saved your name."

    # 2) If the user explicitly asks to remember/save something, store it.
    if REMEMBER_INTENT.search(user_message):
        key, value = _extract_memory_kv(user_message)
        tool_memory_upsert(user_id=user_id, key=key, value=value)
        return "I've saved that information for you."

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": build_system_prompt(user_id)},
        {"role": "user", "content": user_message},
    ]

    for _ in range(max_rounds):
        resp = call_ollama_chat(messages=messages, tools=TOOLS)
        assistant_msg = resp.get("message", {})
        messages.append(assistant_msg)

        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            return (assistant_msg.get("content") or "").strip()
            
        for tc in tool_calls:
            fn = tc.get("function", {}).get("name")
            args = tc.get("function", {}).get("arguments", {})

            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}

            if fn not in TOOL_IMPL:
                result = {"error": f"Unknown tool: {fn}"}
            else:
                result = TOOL_IMPL[fn](user_id=user_id, **args)

            messages.append(
                {
                    "role": "tool",
                    "tool_name": fn,
                    "content": json.dumps(result, default=str) if not isinstance(result, str) else result,
                }
            )

    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"].strip()

    return "I couldn't complete the request. Please try again."
