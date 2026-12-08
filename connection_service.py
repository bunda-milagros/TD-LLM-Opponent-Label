from constants import *

# Only the experiment runs call the model. Summaries, the reference check and the figures work without openai or a key.


def create_yandex_client():
    import openai # Imported here so the rest of the code runs without the API libraries
    if not YANDEX_API_KEY or not YANDEX_FOLDER_ID:
        raise SystemExit("Set YANDEX_API_KEY and YANDEX_FOLDER_ID to run the experiments (see README)")
    return openai.OpenAI(
        api_key=YANDEX_API_KEY,
        base_url="https://ai.api.cloud.yandex.net/v1",
        project=YANDEX_FOLDER_ID,
    )


def run_prompt(instruction, message): # One call: system part (persona + rules) and user part (history), answer as JSON
    client = create_yandex_client()
    response = client.responses.create(
        model=f"gpt://{YANDEX_FOLDER_ID}/{YANDEX_MODEL}",
        instructions=instruction,
        input=message,
        temperature=0.7, # Same as the base article
        max_output_tokens=1300,
        text={"format": {"type": "json_schema", "name": "schema", "schema": PROMPT_SCHEMA}},
    )
    text = response.output_text
    print(text)
    return text
