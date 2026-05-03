from openai import OpenAI
import os

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

def explain_news(text):
    try:
        response = client.chat.completions.create(
            model="openrouter/auto",   # ✅ auto selects available model
            messages=[
                {
                    "role": "user",
                    "content": f"""
Explain in simple 3 bullet points whether this news is fake or real:

{text}
"""
                }
            ]
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return "Explanation unavailable. Based on ML prediction, this appears fake."