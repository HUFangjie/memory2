"""
所有方法的模型请求都要经过 openai 客户端。在这一层统一做四件事，对原方法和加了我们的一视同仁：

1. 把请求改成服务能接受的样子
   - Qwen3、Qwen4 默认会先思考。有的方法关了，有的没关，写记忆时只给几百字，会被思考占满。这里统一关掉。
   - 有的方法会额外要求向量维度，vLLM 对大多数模型会直接拒绝。这里去掉，用模型本来的维度。
   - 千问云端的向量接口一次只收 10 条或 20 条，多了就报错。这里每 10 条发一次，再按原来的顺序拼回去。
2. 服务忙或断线时等一会儿再试。一直不行就停掉整个程序，不能让方法自己吞掉错误、带着残缺的记忆往下跑。
3. 统一联网方式。各方法原来有的听代理设置、有的不听，LightMem 还关掉了证书检查。这里改成：访问外网时都听 HTTPS_PROXY，
   访问本机和内网时都不走代理，证书一律检查。
4. 记下每次调用的次数、异常、空回答和长度，供汇总时判断记忆写得完不完整。
"""
import ipaddress
import json
import logging
import re
import sys
import threading
import time

WAITS = (2, 5, 15, 30, 60)                                         # 秒
EMBED_BATCH = 10

FIELDS = ("calls", "errors", "empty", "cut_off", "bad_json", "lost", "input_tokens", "output_tokens")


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


class LostReplies(logging.Handler):
    """
    数一数原方法自己报了几次写入出错。

    有的回答是合格的 JSON，但结构不是方法要的，方法会记一条日志、丢掉这次内容、接着往下跑。只看回答本身发现不了。
    """

    def emit(self, record):
        if LOG.phase == "write" and (record.levelno >= logging.ERROR or (record.levelno >= logging.WARNING and re.search(r"fail|error", record.getMessage(), re.I))):
            LOG.add("chat", lost=1)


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


class ServiceDown(BaseException):
    """服务一直连不上。继承 BaseException，方法里的 except Exception 拦不住，程序会停下来"""


def _fit_chat(kwargs):
    if re.search(r"qwen[3-9]", str(kwargs.get("model")).lower()):
        body = dict(kwargs.get("extra_body") or {})
        body.setdefault("enable_thinking", False)                  # 阿里云等接口认这个
        body["chat_template_kwargs"] = {"enable_thinking": False, **(body.get("chat_template_kwargs") or {})}      # vLLM 认这个
        kwargs["extra_body"] = body
    return kwargs


def _fit_embedding(kwargs):
    if not str(kwargs.get("model")).startswith("text-embedding-3"):    # 只有 OpenAI 自家这两个模型可以选维度
        kwargs.pop("dimensions", None)
    return kwargs


NET = {}


def is_local(host):
    try:
        return ipaddress.ip_address(host).is_private               # 包括 127.0.0.1
    except ValueError:
        return host == "localhost" or "." not in host


def _fit_network(client):
    """把这个 openai 客户端的联网部分换成我们统一的那个。超时和重试次数是 openai 客户端自己管的，不受影响"""
    import openai
    local = is_local(client.base_url.host)
    if local not in NET or NET[local].is_closed:
        NET[local] = openai.DefaultHttpxClient(trust_env=not local)
    client._client = NET[local]


def _in_batches(send):
    """向量请求太长就分几次发，结果拼成一个。send 发一次请求"""
    def create(self, *args, **kwargs):
        texts = kwargs.get("input")
        if not isinstance(texts, (list, tuple)) or len(texts) <= EMBED_BATCH or isinstance(texts[0], int):         # 一串整数是一条文本的编号，不能拆
            return send(self, *args, **kwargs)
        parts = [send(self, *args, **{**kwargs, "input": list(texts[i:i + EMBED_BATCH])}) for i in range(0, len(texts), EMBED_BATCH)]
        whole = parts[0]
        whole.data = [d for p in parts for d in sorted(p.data, key=lambda d: d.index)]
        for i, d in enumerate(whole.data):
            d.index = i
        for name in ("prompt_tokens", "total_tokens"):
            if whole.usage:
                setattr(whole.usage, name, sum(getattr(p.usage, name, 0) or 0 for p in parts))
        return whole
    return create


def _wrap(cls, kind, fit, note, around=lambda send: send):
    inner = cls.create
    if getattr(inner, "_authmem", False):
        return

    def send(self, *args, **kwargs):
        import openai
        busy = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)       # 超时也算连接错误
        kwargs = fit(kwargs)
        _fit_network(self._client)
        for wait in (*WAITS, None):
            try:
                response = inner(self, *args, **kwargs)
                break
            except busy as e:
                if wait is None:
                    LOG.add(kind, calls=1, errors=1)
                    raise ServiceDown(f"model service still failing after {len(WAITS)} retries: {type(e).__name__}: {e}. "
                                      "Fix the service and run the same command again; it continues where it stopped.") from e
                print(f"[authmem] {type(e).__name__}, retrying in {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
            except Exception:
                LOG.add(kind, calls=1, errors=1)
                raise
        if not kwargs.get("stream"):
            note(response, bool(kwargs.get("response_format")))
        return response
    create = around(send)
    create._authmem = True
    cls.create = create


def install():
    """可以重复调用，只会包一层"""
    from openai.resources.chat.completions import Completions
    from openai.resources.embeddings import Embeddings
    _wrap(Completions, "chat", _fit_chat, _note_chat)
    _wrap(Embeddings, "embedding", _fit_embedding, _note_embedding, _in_batches)
    root = logging.getLogger()
    if not any(isinstance(h, LostReplies) for h in root.handlers):
        root.addHandler(LostReplies())


def unhealthy(rows):
    """
    写记忆时接口报过错，或者一成以上的回答是空的，记忆就可能缺了一块。rows 是 calls_*.json 的内容。

    格式不对不算：那可能是模型带不动这个方法，重做也一样，另外单列。
    """
    return any(r["errors"] or (k.endswith(".chat") and r["empty"] > 0.1 * r["calls"]) for k, r in rows.items() if not k.startswith("answer"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
