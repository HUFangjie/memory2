"""模型调用。核心包只需要一个函数：chat(system, user) -> str。"""
import json
import re


class NoAnswer(ValueError):
    """模型只输出了思考过程，还没说到正文就断了"""


def final_text(text):
    """去掉思考过程，只留正文。思考没有结束，说明输出被截断，没有正文。"""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "<think>" in text:
        raise NoAnswer("output ended inside the thinking part")
    return text.split("</think>")[-1].strip()                    # 有的服务会吃掉开头的 <think>


def parse_json(text):
    """从模型输出里取出 JSON，容忍思考过程、代码块和前后废话"""
    text = re.sub(r"```(?:json)?", "", final_text(text))
    decoder = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            return decoder.raw_decode(text[m.start():])[0]
        except ValueError:
            continue
    raise ValueError("no JSON in model output")


class LLM:
    """带重试和计数的外壳。check(value) 返回 False 或抛错就重问，最多 tries 次，仍不行返回 None。接口错误不拦，直接抛出。"""

    def __init__(self, chat, tries=3):
        self.chat, self.tries = chat, tries
        self.asked = self.calls = self.failures = 0

    def ask_json(self, system, user, check):
        self.asked += 1
        for i in range(self.tries):
            self.calls += 1
            extra = "" if i == 0 else "\n\nYour last answer had the wrong format. Return only the JSON described above."
            text = self.chat(system, user + extra)
            try:
                value = parse_json(text)
                if check(value):
                    return value
            except (ValueError, TypeError, KeyError, AttributeError):
                pass
        self.failures += 1
        return None


def openai_chat(client, model, temperature=0.0, max_tokens=1024, prepare=None):
    """把 OpenAI 兼容的客户端包成 chat 函数。prepare 可以改请求参数，例如关掉 Qwen3 的思考模式。"""
    def chat(system, user):
        kwargs = dict(model=model, temperature=temperature, max_tokens=max_tokens,
                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if prepare:
            kwargs = prepare(kwargs)
        return client.chat.completions.create(**kwargs).choices[0].message.content or ""
    return chat
