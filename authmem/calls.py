"""
记下每次模型调用的次数、异常和长度。

有些记忆方法调用模型失败时自己吞掉异常，只是少存几条，从结果里看不出来。
所以在 openai 客户端这一层记：异常照样往外抛，只是先记一笔。
"""
import json
import threading

FIELDS = ("calls", "errors", "empty", "cut_off", "bad_json", "input_tokens", "output_tokens")


class CallLog:
    """phase: write 原方法写入；authmem 我们的模块；answer 检索和回答"""

    def __init__(self):
        self.lock, self.phase, self.data = threading.Lock(), "write", {}

    def start(self):
        with self.lock:
            self.data = {}

    def add(self, kind, **counts):
        with self.lock:
            row = self.data.setdefault(f"{self.phase}.{kind}", dict.fromkeys(FIELDS, 0))
            for k, v in counts.items():
                row[k] += v or 0

    def snapshot(self):
        with self.lock:
            return {k: dict(v) for k, v in self.data.items()}

    def since(self, before):
        now = self.snapshot()
        out = {k: {f: v[f] - before.get(k, {}).get(f, 0) for f in FIELDS} for k, v in now.items()}
        return {k: v for k, v in out.items() if any(v.values())}


LOG = CallLog()


def _parsed(response):
    try:
        return response.parse() if not hasattr(response, "usage") and hasattr(response, "parse") else response
    except Exception:                                              # 只是记账，读不出来就不记长度
        return None


def _note_chat(response, wants_json):
    r = _parsed(response)
    usage, choices = getattr(r, "usage", None), getattr(r, "choices", None) or []
    text = (getattr(getattr(choices[0], "message", None), "content", None) or "") if choices else ""
    bad = False
    if wants_json and text:
        from .llm import parse_json
        try:
            parse_json(text)
        except ValueError:
            bad = True
    LOG.add("chat", calls=1, empty=not text, cut_off=bool(choices) and getattr(choices[0], "finish_reason", None) == "length", bad_json=bad,
            input_tokens=getattr(usage, "prompt_tokens", 0), output_tokens=getattr(usage, "completion_tokens", 0))


def _note_embedding(response, _):
    LOG.add("embedding", calls=1, input_tokens=getattr(getattr(_parsed(response), "usage", None), "prompt_tokens", 0))


def _wrap(cls, kind, note):
    inner = cls.create
    if getattr(inner, "_authmem", False):
        return

    def create(self, *args, **kwargs):
        try:
            response = inner(self, *args, **kwargs)
        except Exception:
            LOG.add(kind, calls=1, errors=1)
            raise
        if not kwargs.get("stream"):
            note(response, bool(kwargs.get("response_format")))
        return response
    create._authmem = True
    cls.create = create


def install():
    """可以重复调用，只会包一层"""
    from openai.resources.chat.completions import Completions
    from openai.resources.embeddings import Embeddings
    _wrap(Completions, "chat", _note_chat)
    _wrap(Embeddings, "embedding", _note_embedding)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
