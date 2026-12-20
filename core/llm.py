# using model routing for different tasks
from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq


def get_llm(task: str = "default"):
    """Return a task-specific LLM with automatic cross-provider fallback."""

    if task == "fast":
        # title generation and map-step chunk summaries
        primary = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
        fallback = ChatGoogleGenerativeAI(model="gemma-4-26b-a4b-it", temperature=0.2)

    elif task == "summarise":
        # combining partial summaries into final bullet points
        primary = ChatGoogleGenerativeAI(model="gemma-4-26b-a4b-it", temperature=0.3)
        fallback = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

    elif task == "extract":
        # action items, key decisions, open questions (needs strong reasoning)
        primary = ChatGroq(model="openai/gpt-oss-120b", temperature=0.1)
        fallback = ChatGoogleGenerativeAI(model="gemma-4-26b-a4b-it", temperature=0.1)

    elif task == "rag":
        # interactive QnA over retrieved chunks
        primary = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)
        fallback = ChatGoogleGenerativeAI(model="gemma-4-26b-a4b-it", temperature=0.2)

    else:
        primary = ChatGoogleGenerativeAI(model="gemma-4-26b-a4b-it", temperature=0.3)
        fallback = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)

    return primary.with_fallbacks([fallback])