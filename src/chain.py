"""LangChain + Gemini orchestration."""

import json
import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.parser import ParsedChat
from src.schemas import ChatAnalysis

load_dotenv()

SYSTEM_PROMPT = """You are an insightful, witty relationship and communication analyst.
Analyze the provided WhatsApp chat history and pre-computed messaging stats.

Rules:
- Base your judgements strictly on the chat messages and stats provided.
- Use exact, short direct quotes from the chat for the evidence fields.
- Be balanced, grounded, and specific—avoid generic platitudes.
- If the chat is too short to be certain, reflect that in lower scores.
"""

USER_PROMPT = """Pre-computed stats:
{stats}

Chat history:
{chat_history}
"""


def build_chain():
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.3,
    )

    structured_llm = llm.with_structured_output(ChatAnalysis)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT),
        ]
    )

    return prompt | structured_llm


def analyze_chat(parsed_chat: ParsedChat) -> ChatAnalysis:
    chain = build_chain()
    result = chain.invoke(
        {
            "stats": json.dumps(parsed_chat.stats, indent=2),
            "chat_history": parsed_chat.formatted_text,
        }
    )

    if not isinstance(result, ChatAnalysis):
        raise TypeError(f"Expected ChatAnalysis, got {type(result).__name__}")

    return result