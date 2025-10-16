# app.py
import os
import asyncio
from dotenv import load_dotenv

import chainlit as cl
from chainlit import Message

# Google GenAI import (official package)
# Example usage from Google docs: `from google import genai`
from google import genai

# Load .env
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

# Create Genie/Gemini client. If you prefer ADC you can omit api_key and use ADC instead.
client = genai.Client(api_key=API_KEY)

# Choose the model you have access to (adjust name as needed)
DEFAULT_MODEL = "gemini-2.5-flash"  # change if you have access to a different model

@cl.on_chat_start
async def on_chat_start():
    """Optional welcome message when a new chat starts."""
    await Message(content="👋 Hi — I'm your Gemini-powered assistant. Ask me anything!").send()

@cl.on_message
async def on_message(message: cl.Message):
    """
    Called every time the user sends a message.
    We call the synchronous GenAI client in an executor to avoid blocking Chainlit's event loop.
    """
    user_text = message.content or ""
    await Message(content="Thinking...").send()

    loop = asyncio.get_running_loop()

    try:
        # run the blocking call in a thread pool to keep the handler async
        response = await loop.run_in_executor(
            None,
            lambda: client.models.generate_content(
                model=DEFAULT_MODEL,
                contents=user_text,
            )
        )

        # The SDK returned object commonly exposes `.text` (see Google GenAI docs).
        # Fallback to str(response) if `.text` isn't present.
        reply_text = getattr(response, "text", None)
        if not reply_text:
            # Some SDK versions return different attributes; try some fallbacks
            reply_text = getattr(response, "output", None) or getattr(response, "content", None)
        if not reply_text:
            reply_text = str(response)

        await Message(content=reply_text).send()

    except Exception as e:
        # Friendly error message in UI and a console print for debugging
        await Message(content="⚠️ I ran into an error while contacting Gemini. See console for details.").send()
        print("Gemini call failed:", type(e).__name__, str(e))
