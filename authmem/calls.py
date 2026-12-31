"""
所有方法的模型请求都要经过 openai 客户端。在这一层统一做五件事，对原方法和加了我们的一视同仁：

1. 把请求改成服务能接受的样子
   - Qwen3、Qwen4、DeepSeek、GLM、Kimi 等默认会先思考。有的方法关了，有的没关，写记忆时只给几百字，会被思考占满。这里统一关掉。
     有的服务不认这个开关，或者不认按结构回答（json_schema，A-MEM 要用）：报错说到它时就换一种写法重发一次，以后都按新写法。
   - 有的方法会额外要求向量维度，vLLM 对大多数模型会直接拒绝。这里去掉，用模型本来的维度。
   - 千问云端的向量接口一次只收 10 条或 20 条，多了就报错。这里每 10 条发一次，再按原来的顺序拼回去。
2. 服务忙或断线时等一会儿再试。一直不行就停掉整个程序，不能让方法自己吞掉错误、带着残缺的记忆往下跑。
   每次请求最多等多久也在这里定。原来各方法从 30 秒到 10 分钟不等，还会自己再重试两次，断了的连接能让一步卡上两小时。
3. 统一联网方式。各方法原来有的听代理设置、有的不听，LightMem 还关掉了证书检查。这里改成：访问外网时都听 HTTPS_PROXY，
   访问本机和内网时都不走代理，证书一律检查。
4. 记下每次调用的次数、异常、空回答、长度和用时，供汇总时判断记忆写得完不完整。
   写记忆时另外逐次留底：问了什么、答了什么、用了多久、接口说自己是哪个模型。用时不算排队重试。
5. 原方法写记忆时，每次回答的长度上限统一放到 8192 个词元。框架里有的方法只给 384 或 512，总结写到一半被截断，
   那次内容就丢了或者退回去存原文，测到的就不是这个方法本来的样子。只管写记忆，回答问题和我们自己的提问不动。
"""
import contextlib
import gzip
import ipaddress
import json
import logging
import re
import sys
import threading
import time

WAITS = (2, 5, 15, 30, 60)                                         # 秒
PATIENCE = {False: 300, True: 900}                                 # 秒。每次请求最多等多久：外网，本机（自己的显卡要排队）
WRITE_ROOM = 8192
EMBED_BATCH = 10

FIELDS = ("calls", "errors", "empty", "cut_off", "bad_json", "lost", "input_tokens", "output_tokens", "seconds")
HERE = threading.local()                                           # 当前线程要不要把每次调用另外收集一份，见 capture


class CallLog:
    """phase: write 原方法写入；authmem 我们的模块；answer 检索和回答"""

    def __init__(self):
        self.lock, self.phase, self.data = threading.Lock(), "write", {}
        self.trace, self.session = None, None
        self.roomy = False                                         # 正在替某个记忆方法写记忆，见 WRITE_ROOM

    def open_trace(self, path):
        """从现在起逐次留底，写进 path（一行一次调用）"""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        self.trace, self.session = path, None

    def close_trace(self):
        """写完一个用户：压缩成 .gz，不再留底"""
        path, self.trace = self.trace, None
        if path is not None and path.exists():
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(gzip.compress(path.read_bytes(), mtime=0))
            tmp.replace(path.with_name(path.name + ".gz"))
            path.unlink()

    def note(self, row):
        for kept in getattr(HERE, "kept", ()):
            kept.append(row)
        if self.trace is not None:
            with self.lock:
                with open(self.trace, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(phase=self.phase, session=self.session, **row), ensure_ascii=False) + "\n")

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


@contextlib.contextmanager
def capture():
    """这个线程在里面发出的每次调用，都收进返回的列表：messages、reply、input_tokens、output_tokens、seconds、model、finish"""
    kept, before = [], getattr(HERE, "kept", ())
    HERE.kept = (*before, kept)
    try:
        yield kept
    finally:
        HERE.kept = before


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


def _plain(messages):
    """只留文字，方便存盘"""
    return [dict(role=m.get("role"), content=m.get("content")) if isinstance(m, dict) else dict(role=getattr(m, "role", None), content=str(getattr(m, "content", ""))) for m in messages or []]


def _note_chat(response, kwargs, seconds):
    r = _parsed(response)
    usage, choices = getattr(r, "usage", None), getattr(r, "choices", None) or []
    text = (getattr(getattr(choices[0], "message", None), "content", None) or "") if choices else ""
    finish = getattr(choices[0], "finish_reason", None) if choices else None
    bad = False
    if kwargs.get("response_format") and text:
        from .llm import parse_json
        try:
            parse_json(text)
        except ValueError:
            bad = True
    tokens = dict(input_tokens=getattr(usage, "prompt_tokens", 0) or 0, output_tokens=getattr(usage, "completion_tokens", 0) or 0)
    LOG.add("chat", calls=1, empty=not text, cut_off=finish == "length", bad_json=bad, seconds=seconds, **tokens)
    LOG.note(dict(kind="chat", at=round(time.time(), 1), seconds=seconds, asked=kwargs.get("model"), model=getattr(r, "model", None), finish=finish, **tokens,
                  messages=_plain(kwargs.get("messages")), reply=text))


def _note_embedding(response, kwargs, seconds):
    r, texts = _parsed(response), kwargs.get("input")
    tokens = getattr(getattr(r, "usage", None), "prompt_tokens", 0) or 0
    LOG.add("embedding", calls=1, input_tokens=tokens, seconds=seconds)
    LOG.note(dict(kind="embedding", at=round(time.time(), 1), seconds=seconds, asked=kwargs.get("model"), model=getattr(r, "model", None), input_tokens=tokens, texts=len(texts) if isinstance(texts, (list, tuple)) else 1))


class ServiceDown(BaseException):
    """服务一直连不上。继承 BaseException，方法里的 except Exception 拦不住，程序会停下来"""


THINKERS = r"qwen[3-9]|deepseek|glm|kimi|minimax|mimo"
REFUSED = set()                                                    # (模型, 什么)：这个模型的服务不认的写法，遇到一次就记住


def _fit_chat(kwargs):
    model = str(kwargs.get("model"))
    if re.search(THINKERS, model.lower()) and (model, "thinking") not in REFUSED:
        body = dict(kwargs.get("extra_body") or {})
        body.setdefault("enable_thinking", False)                  # 阿里云等接口认这个
        body["chat_template_kwargs"] = {"enable_thinking": False, **(body.get("chat_template_kwargs") or {})}      # vLLM 认这个
        kwargs["extra_body"] = body
    shape = kwargs.get("response_format")
    if isinstance(shape, dict) and shape.get("type") == "json_schema" and (model, "schema") in REFUSED:
        want = json.dumps((shape.get("json_schema") or {}).get("schema"), ensure_ascii=False)
        kwargs["response_format"] = {"type": "json_object"}
        kwargs["messages"] = [*kwargs["messages"], {"role": "user", "content": f"Return JSON only, matching this JSON schema exactly: {want}"}]
    if LOG.roomy and LOG.phase == "write":
        kwargs["max_tokens"] = WRITE_ROOM
    return kwargs


def _refused(kwargs, error):
    """报错说的是不认某个写法时，记下来并返回 True，换一种写法重发"""
    model, text = str(kwargs.get("model")), str(error).lower()
    shape = kwargs.get("response_format")
    for what, hit in (("thinking", re.search(r"enable_thinking|chat_template_kwargs", text) and (kwargs.get("extra_body") or {}).get("chat_template_kwargs")),
                      ("schema", re.search(r"json_schema|response_format", text) and isinstance(shape, dict) and shape.get("type") == "json_schema")):
        if hit:                                                    # 几个线程可能同时碰到，各自重发一次；换过写法的请求不会再走到这里
            if (model, what) not in REFUSED:
                print(f"[authmem] {model} does not take this {what} setting; using another form from now on", file=sys.stderr, flush=True)
            REFUSED.add((model, what))
            return True
    return False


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
    """把这个 openai 客户端的联网部分换成我们统一的那个，关掉它自己的重试。返回每次最多等多久"""
    import openai
    local = is_local(client.base_url.host)
    if local not in NET or NET[local].is_closed:
        NET[local] = openai.DefaultHttpxClient(trust_env=not local)
    client._client, client.max_retries = NET[local], 0
    return PATIENCE[local]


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
        first, kwargs = kwargs, fit(dict(kwargs))
        patience = _fit_network(self._client)
        waits = [*WAITS, None]
        while True:
            start = time.time()
            try:
                response = inner(self, *args, **{**kwargs, "timeout": patience})
                seconds = round(time.time() - start, 3)
                break
            except openai.BadRequestError as e:
                if kind == "chat" and _refused(kwargs, e):
                    kwargs = fit(dict(first))
                    if (str(kwargs.get("model")), "thinking") in REFUSED and kwargs.get("extra_body"):       # 有的方法自己也写了这个开关
                        kwargs["extra_body"] = {k: v for k, v in kwargs["extra_body"].items() if k not in ("enable_thinking", "chat_template_kwargs")}
                    continue
                LOG.add(kind, calls=1, errors=1)
                raise
            except busy as e:
                wait = waits.pop(0)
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
            note(response, kwargs, seconds)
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
