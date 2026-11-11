import json
import os

MODELS_PATH = "course_models.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def load_model_id(path=MODELS_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["hosted_chat_model"]


def build_messages(favourite_shows, theme):
    """Build the chat messages from the favourites' descriptions and an optional theme."""
    lines = [f"- {show['title']}: {show['description']}" for show in favourite_shows]
    user_text = "These are TV shows I like:\n" + "\n".join(lines)
    if theme:
        user_text += f"\n\nTheme for the new show: {theme}"
    user_text += (
        "\n\nInvent one new, original, fictional TV show inspired by them. "
        "Answer with exactly these three headings:\n"
        "Title:\nGenre:\nPitch: (100 to 150 words)"
    )
    return [
        {"role": "system", "content": "You invent original TV show ideas. Do not copy existing shows."},
        {"role": "user", "content": user_text},
    ]


def create_client():
    """Create the OpenRouter client. Called only when the user chooses this option."""
    from openai import OpenAI

    return OpenAI(
        base_url=OPENROUTER_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=0,
        timeout=60,
    )


def generate_show(client, model_id, favourite_shows, theme):
    """Return the model's answer text, or raise ValueError if it is empty."""
    response = client.chat.completions.create(
        model=model_id,
        messages=build_messages(favourite_shows, theme),
        max_tokens=512,
    )
    text = response.choices[0].message.content
    if not text or not text.strip():
        raise ValueError("the model returned an empty answer")
    return text.strip()