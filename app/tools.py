import re
from datetime import datetime
from typing import Any, Dict

from .db import memory_col, history_col, admin_roles_col
from .config import DEFAULT_ASSISTANT_ROLE

def get_forced_role(user_id: str) -> str:
    admin = admin_roles_col.find_one({"user_id": user_id, "locked": True}, {"_id": 0})
    if admin and admin.get("role"):
        return admin["role"]

    doc = memory_col.find_one({"user_id": user_id, "key": "assistant_role"}, {"_id": 0})
    if doc and doc.get("value"):
        return doc["value"]

    return DEFAULT_ASSISTANT_ROLE

def tool_memory_search(user_id: str, query: str, limit: int = 5) -> Dict[str, Any]:
    regex = {"$regex": re.escape(query), "$options": "i"}
    results = list(memory_col.find(
        {"user_id": user_id, "$or": [{"key": regex}, {"value": regex}]},
        {"_id": 0}
    ).limit(limit))
    return {"count": len(results), "items": results}

def tool_memory_upsert(user_id: str, key: str, value: str) -> Dict[str, Any]:
    memory_col.update_one(
        {"user_id": user_id, "key": key},
        {"$set": {"value": value, "updated_at": datetime.utcnow()}},
        upsert=True
    )
    return {"ok": True}

def tool_history_fetch(user_id: str, limit: int = 10) -> Dict[str, Any]:
    items = list(history_col.find({"user_id": user_id}, {"_id": 0}).sort("created_at", -1).limit(limit))
    items.reverse()
    return {"count": len(items), "items": items}

def tool_role_get(user_id: str) -> Dict[str, Any]:
    return {"role": get_forced_role(user_id)}

def tool_role_set(user_id: str, role: str) -> Dict[str, Any]:
    admin = admin_roles_col.find_one({"user_id": user_id, "locked": True}, {"_id": 0})
    if admin:
        return {"ok": False, "error": "Role is locked by admin."}

    memory_col.update_one(
        {"user_id": user_id, "key": "assistant_role"},
        {"$set": {"value": role, "updated_at": datetime.utcnow()}},
        upsert=True
    )
    return {"ok": True, "role": role}
