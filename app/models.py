from pydantic import BaseModel

class ChatRequest(BaseModel):
    user_id: str
    message: str

class ChatResponse(BaseModel):
    answer: str

class AdminRoleRequest(BaseModel):
    user_id: str
    role: str
    locked: bool = True
