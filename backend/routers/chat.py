"""
Chatbot router for the Recruitment Assistant.

Exposes:
- POST /api/chat
- DELETE /api/chat/session/{session_id}
"""

from fastapi import APIRouter, Depends, HTTPException

from backend.chatbot.engine import get_chatbot_engine
from backend.schemas import ChatRequest, ChatResponse, ChatSessionClearResponse
from backend.state import AppState, get_app_state

router = APIRouter(prefix="/api/chat", tags=["Chatbot"])


@router.post("", response_model=ChatResponse)
def post_chat_message(
    payload: ChatRequest,
    state: AppState = Depends(get_app_state),
) -> ChatResponse:
    """Process a natural-language user message through the Recruitment Assistant."""
    engine = get_chatbot_engine()
    try:
        result = engine.ask(
            message=payload.message,
            state=state,
            session_id=payload.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to process the assistant request right now.",
        ) from exc

    return ChatResponse(**result)


@router.delete("/session/{session_id}", response_model=ChatSessionClearResponse)
def clear_chat_session(session_id: str) -> ChatSessionClearResponse:
    """Clear conversation context for a chat session."""
    engine = get_chatbot_engine()
    cleared = engine.clear_session(session_id=session_id)
    return ChatSessionClearResponse(session_id=session_id, cleared=cleared)
