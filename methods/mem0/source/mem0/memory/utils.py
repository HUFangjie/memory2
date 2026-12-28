import json
import re

from mem0.configs.prompts import FACT_RETRIEVAL_PROMPT


def get_fact_retrieval_messages(message):
    return FACT_RETRIEVAL_PROMPT, f"Input:\n{message}"


def parse_messages(messages):
    response = ""
    for msg in messages:
        if msg["role"] == "system":
            response += f"system: {msg['content']}\n"
        if msg["role"] == "user":
            response += f"user: {msg['content']}\n"
        if msg["role"] == "assistant":
            response += f"assistant: {msg['content']}\n"
    return response


def format_entities(entities):
    if not entities:
        return ""

    formatted_lines = []
    for entity in entities:
        simplified = f"{entity['source']} -- {entity['relatationship']} -- {entity['destination']}"
        formatted_lines.append(simplified)

    return "\n".join(formatted_lines)


def remove_code_blocks(content: str) -> str:
    """
    Removes enclosing code block markers ```[language] and ``` from a given string.

    Remarks:
    - The function uses a regex pattern to match code blocks that may start with ``` followed by an optional language tag (letters or numbers) and end with ```.
    - If a code block is detected, it returns only the inner content, stripping out the markers.
    - If no code block markers are found, the original content is returned as-is.
    """
    pattern = r"^```[a-zA-Z0-9]*\n([\s\S]*?)\n```$"
    match = re.match(pattern, content.strip())
    return match.group(1).strip() if match else content.strip()


def get_image_description(image_obj, llm, vision_details):
    """
    Get the description of the image
    """

    if isinstance(image_obj, str):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "A user is providing an image. Provide a high level description of the image and do not include any additional text.",
                    },
                    {"type": "image_url", "image_url": {"url": image_obj, "detail": vision_details}},
                ],
            },
        ]
    else:
        messages = [image_obj]

    response = llm.generate_response(messages=messages)
    return response


def parse_vision_messages(messages, llm=None, vision_details="auto"):
    """
    Parse the vision messages from the messages
    """
    returned_messages = []
    for msg in messages:
        if msg["role"] == "system":
            returned_messages.append(msg)
            continue

        # Handle message content
        if isinstance(msg["content"], list):
            # Multiple image URLs in content
            description = get_image_description(msg, llm, vision_details)
            returned_messages.append({"role": msg["role"], "content": description})
        elif isinstance(msg["content"], dict) and msg["content"].get("type") == "image_url":
            # Single image content
            image_url = msg["content"]["image_url"]["url"]
            try:
                description = get_image_description(image_url, llm, vision_details)
                returned_messages.append({"role": msg["role"], "content": description})
            except Exception:
                raise Exception(f"Error while downloading {image_url}.")
        else:
            # Regular text content
            returned_messages.append(msg)

    return returned_messages


FACT_KEYS = ("fact", "text", "memory", "content")


def read_facts(response: str) -> list:
    """
    Read the extracted facts, whatever wrapper the model put around them.

    The prompt asks for {"facts": ["..."]}, but some models return a bare list, use another key, or wrap
    each fact in an object. Taking only the exact shape would silently drop what the user said.
    Raises ValueError when no list of facts can be found.
    """
    data = json.loads(response)
    if isinstance(data, list) and data and all(isinstance(x, dict) and isinstance(x.get("facts"), list) for x in data):
        data = [f for x in data for f in x["facts"]]
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if "facts" in data:
            data = data["facts"] or []
        elif not data:
            data = []
        elif len(lists) == 1:
            data = lists[0]
        elif any(k in data for k in FACT_KEYS):
            data = [data]
    if isinstance(data, str):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"no list of facts in the reply: {response[:200]}")
    facts = []
    for item in data:
        if isinstance(item, dict):
            texts = [v for k, v in item.items() if k in FACT_KEYS and isinstance(v, str)] or [v for v in item.values() if isinstance(v, str)]
            if len(texts) != 1:
                raise ValueError(f"cannot tell the fact in: {str(item)[:200]}")
            item = texts[0]
        if not isinstance(item, str):
            raise ValueError(f"a fact is not text: {str(item)[:200]}")
        if item.strip():
            facts.append(item)
    return facts
