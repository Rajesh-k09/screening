"""
Chatbot Engine: Coordinates Session Context, Live Data Routing,
Documentation Retrieval, and Privacy/Advisory Enforcement.
"""

import threading
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from backend.chatbot.knowledge_base import ProjectKnowledgeBase
from backend.chatbot.live_data import handle_live_query
from backend.chatbot.privacy import ADVISORY_NOTE, redact_sensitive_info, sanitize_user_input
from backend.state import AppState


class ChatbotEngine:
    """Thread-safe conversational orchestrator for the Recruitment Assistant."""

    MAX_SESSIONS = 200

    def __init__(self) -> None:
        self.kb = ProjectKnowledgeBase()
        self._sessions: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def _get_or_create_session(self, session_id: Optional[str]) -> tuple[str, Dict[str, Any]]:
        sid = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        with self._lock:
            if sid not in self._sessions:
                if len(self._sessions) >= self.MAX_SESSIONS:
                    self._sessions.popitem(last=False)
                self._sessions[sid] = {
                    "history": [],
                    "last_job_id": None,
                    "last_candidate_id": None,
                    "last_topic": None,
                }
            else:
                self._sessions.move_to_end(sid)
            return sid, self._sessions[sid]

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def get_session_history(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock:
            sess = self._sessions.get(session_id)
            return list(sess["history"]) if sess else []

    def ask(self, message: str, state: AppState, session_id: Optional[str] = None) -> Dict[str, Any]:
        clean_msg = sanitize_user_input(message)
        if not clean_msg:
            return {
                "session_id": session_id or str(uuid.uuid4()),
                "reply": "Please type a question about candidate screening, recruitment analytics, or the project.",
                "intent": "empty",
                "sources": [],
                "advisory_note": ADVISORY_NOTE,
            }

        sid, sess = self._get_or_create_session(session_id)

        # Gather known candidate names only for redaction (never exposed)
        forbidden_names: List[str] = []
        if "candidate_name" in state.ida_df.columns:
            forbidden_names = state.ida_df["candidate_name"].dropna().astype(str).unique().tolist()

        # Route to live data first, else project knowledge retrieval
        live_res = handle_live_query(clean_msg, state, sess)
        if live_res is not None:
            raw_reply, intent, sources = live_res
        else:
            raw_reply, sources = self.kb.query(clean_msg, top_k=2, context=sess)
            intent = "project_knowledge"

        safe_user = redact_sensitive_info(clean_msg, forbidden_names)
        safe_reply = redact_sensitive_info(raw_reply, forbidden_names)

        with self._lock:
            sess["history"].append({"role": "user", "content": safe_user})
            sess["history"].append({"role": "assistant", "content": safe_reply})
            if len(sess["history"]) > 30:
                sess["history"] = sess["history"][-30:]

        return {
            "session_id": sid,
            "reply": safe_reply,
            "intent": intent,
            "sources": sources,
            "advisory_note": ADVISORY_NOTE,
        }


_ENGINE_LOCK = threading.Lock()
_ENGINE_INSTANCE: Optional[ChatbotEngine] = None


def get_chatbot_engine() -> ChatbotEngine:
    global _ENGINE_INSTANCE
    if _ENGINE_INSTANCE is None:
        with _ENGINE_LOCK:
            if _ENGINE_INSTANCE is None:
                _ENGINE_INSTANCE = ChatbotEngine()
    return _ENGINE_INSTANCE
