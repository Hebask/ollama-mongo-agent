from fastapi import FastAPI
from .models import ChatRequest, ChatResponse, AdminRoleRequest
from .agent import agent_loop, save_history
from .db import admin_roles_col
from datetime import datetime

app = FastAPI(title="Ollama + MongoDB Atlas Role-Based Agent (Modular)")

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    save_history(req.user_id, "user", req.message)
    answer = agent_loop(req.user_id, req.message)
    save_history(req.user_id, "assistant", answer)
    return ChatResponse(answer=answer)

@app.post("/admin/role")
def set_admin_role(req: AdminRoleRequest):
    admin_roles_col.update_one(
        {"user_id": req.user_id},
        {"$set": {"role": req.role, "locked": req.locked, "updated_at": datetime.utcnow()}},
        upsert=True
    )
    return {"ok": True}
