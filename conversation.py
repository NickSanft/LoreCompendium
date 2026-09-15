import logging
import queue as _queue_module
from typing import Optional

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.constants import END, START
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import create_react_agent

import document_engine
from lore_utils import MessageSource, SYSTEM_DESCRIPTION, THINKING_OLLAMA_MODEL

logger = logging.getLogger(__name__)

_stream_queues: dict[str, _queue_module.Queue] = {}

CONVERSATION_NODE = "conversation"
MAX_HISTORY_MESSAGES = 20  # retain the last ~10 exchanges to cap memory growth


def get_system_description():
    """
    Format the chatbot's system role description dynamically by including tools from the list.
    """
    return f"""
Role:
    {SYSTEM_DESCRIPTION}

Tools:
    search_documents: Search local documents. Use this for questions about anything you are not aware of.
    """


@tool
def search_documents(query: str) -> str:
    """Search indexed local documents for information."""
    return document_engine.query_documents(query)


# Set description dynamically so the LLM knows when to invoke this tool
search_documents.description = (
    f"Search the local document library for information. "
    f"The documents relate to: {SYSTEM_DESCRIPTION} "
    f"Use this tool for any question the user asks that might be covered in the documents "
    f"rather than answered from general knowledge."
)


def get_config_values(config: RunnableConfig) -> RunnableConfig:
    metadata = config.get("metadata", {})
    config_values: RunnableConfig = {
        "configurable": {
            "user_id": metadata.get("user_id"),
            "thread_id": metadata.get("thread_id"),
        },
        "metadata": metadata
    }
    return config_values


def conversation(state: MessagesState, config: RunnableConfig):
    messages = list(state["messages"])

    # Trim history to prevent unbounded memory growth (~10 exchanges)
    if len(messages) > MAX_HISTORY_MESSAGES:
        messages = messages[-MAX_HISTORY_MESSAGES:]

    logger.debug(f"History length: {len(messages)} messages")
    if messages:
        logger.debug(f"Latest message: {messages[-1].content if hasattr(messages[-1], 'content') else messages[-1]}")

    # Pass the full accumulated history so the inner agent has conversation context
    inputs = {"messages": [("system", get_system_description())] + messages}

    sq = _stream_queues.get(config.get("configurable", {}).get("user_id", ""))
    final_state = None

    if sq is not None:
        from langchain_core.messages import AIMessageChunk
        streamed_text = ""
        for chunk, metadata in conversation_react_agent.stream(
            inputs, config=get_config_values(config), stream_mode="messages"
        ):
            if isinstance(chunk, AIMessageChunk) and chunk.content and not chunk.tool_call_chunks:
                streamed_text += chunk.content
                sq.put(chunk.content)
        resp = streamed_text
    else:
        for s in conversation_react_agent.stream(inputs, config=get_config_values(config), stream_mode="values"):
            final_state = s
            if "messages" in s and s["messages"]:
                latest = s["messages"][-1]
                if hasattr(latest, 'tool_calls') and latest.tool_calls:
                    logger.debug(f"Tool calls: {[tc.get('name', '') for tc in latest.tool_calls]}")
        resp = final_state["messages"][-1].content if final_state and "messages" in final_state else ""

    # Must be an AIMessage: MessagesState coerces a bare string to a HumanMessage,
    # which checkpointed every reply as a user turn, so on the next message the
    # model read its own previous answers as things the user had said.
    return {"messages": [AIMessage(content=resp)]}


def get_source_info(source: MessageSource, user_id: str) -> str:
    """Generate source information based on the messaging platform."""
    if source == MessageSource.DISCORD_TEXT:
        return f"User is texting from Discord (User ID: {user_id})"
    elif source == MessageSource.DISCORD_VOICE:
        return f"User is speaking from Discord (User ID: {user_id}). Please answer in 30 words or less."
    return f"User is interacting via CLI (User ID: {user_id})"


def format_prompt(prompt: str, source: MessageSource, user_id: str) -> str:
    """Format the final prompt for the chatbot."""
    return f"""
    Context:
        {get_source_info(source, user_id)}
    Question:
        {prompt}
    """


def ask_stuff(base_prompt: str, user_id: str, source: MessageSource, stream_queue=None,
              display_name: Optional[str] = None) -> str:
    """Answer *base_prompt* in the conversation thread belonging to *user_id*.

    *user_id* is the conversation memory key and is used verbatim, so it must be
    unique per person: pass a stable account ID, not a username. It was once
    stripped to alphanumerics, which merged distinct users such as "a.b" and
    "ab" into one shared memory. *display_name* is what the model is told to
    call the user, and defaults to *user_id*.
    """
    full_prompt = format_prompt(base_prompt, source, display_name or user_id)

    logger.debug(f"[CONVERSATION] → {THINKING_OLLAMA_MODEL}"
                 f"\n  system : {get_system_description()}"
                 f"\n  prompt : {full_prompt}")

    if stream_queue is not None:
        _stream_queues[user_id] = stream_queue

    try:
        config = {"configurable": {"user_id": user_id, "thread_id": user_id}}
        inputs = {"messages": [("user", full_prompt)]}

        final_state = None
        for s in app.stream(inputs, config=config, stream_mode="values"):
            final_state = s
            message = s["messages"][-1] if "messages" in s and s["messages"] else None
            if message:
                content = message[1] if isinstance(message, tuple) else getattr(message, "content", str(message))
                logger.debug(f"[CONVERSATION] ← message: {content!r}")

        final_text = ""
        if final_state and "messages" in final_state and final_state["messages"]:
            last_msg = final_state["messages"][-1]
            final_text = last_msg.content if hasattr(last_msg, 'content') else str(last_msg)

        logger.debug(f"[CONVERSATION] final response: {final_text!r}")
        return final_text
    finally:
        _stream_queues.pop(user_id, None)
        if stream_queue is not None:
            stream_queue.put(None)  # sentinel


ollama_instance = ChatOllama(model=THINKING_OLLAMA_MODEL)
conversation_tools = [search_documents]
conversation_react_agent = create_react_agent(ollama_instance, conversation_tools)

workflow = StateGraph(MessagesState)

workflow.add_edge(START, CONVERSATION_NODE)
workflow.add_node(CONVERSATION_NODE, conversation)
workflow.add_edge(CONVERSATION_NODE, END)

app = workflow.compile(checkpointer=MemorySaver())
