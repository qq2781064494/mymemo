"""capture 业务入口：负责把对话写入底层 conversation 表。"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.conversation import Conversation
from app.memo.storage import capture_message as capture_message_in_store
from app.memo.storage import capture_turn as capture_turn_in_store


async def capture_message(
    session: AsyncSession,
    session_id: str,
    user_id: str,
    role: str,
    content: str,
) -> Conversation:
    """保存单条消息。"""
    return await capture_message_in_store(
        session,
        session_id=session_id,
        user_id=user_id,
        role=role,
        content=content,
    )


async def capture_turn(
    session: AsyncSession,
    session_id: str,
    user_id: str,
    user_text: str,
    assistant_text: str,
) -> tuple[Conversation, Conversation]:
    """一次性保存一轮 user/assistant 对话。"""
    return await capture_turn_in_store(
        session,
        session_id=session_id,
        user_id=user_id,
        user_text=user_text,
        assistant_text=assistant_text,
    )
