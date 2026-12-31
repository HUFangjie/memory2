"""发给模型服务的请求：关掉思考、长的向量请求分几次发、联网方式统一。"""
import pytest

openai = pytest.importorskip("openai")
from authmem import calls
from fakes import fake_openai, vector


class Model:
    def __init__(self):
        self.requests = []

    def __call__(self, system, user):
        return "B"


@pytest.fixture
def service(monkeypatch):
    model = Model()
    fake_openai(monkeypatch, model)
    calls.install()
    return model, openai.OpenAI(base_url="http://127.0.0.1:1/v1", api_key="EMPTY")


@pytest.mark.parametrize("name, off", [("Qwen3-8B", True), ("qwen3.8-max", True), ("qwen4-max", True), ("org/Qwen4-35B-A3B", True), ("gpt-4o-mini", False), ("qwen2.5-7b-instruct", False)])
def test_thinking_is_off_for_qwen3_and_later(service, name, off):
    model, client = service
    client.chat.completions.create(model=name, messages=[{"role": "user", "content": "hi"}])
    body = model.requests[-1]["extra_body"]
    assert (bool(body) and body["enable_thinking"] is False and body["chat_template_kwargs"] == {"enable_thinking": False}) == off


def test_room_and_patience(service, monkeypatch):
    """原方法写记忆时不让框架的小上限把话截断；动手考、问门和自检照原来的上限。断了的连接最多等 5 分钟就重发"""
    model, client = service
    ask = lambda c=client: c.chat.completions.create(model="m", max_tokens=384, timeout=30, messages=[{"role": "user", "content": "hi"}]) and model.requests[-1]
    assert (ask()["max_tokens"], ask()["timeout"]) == (384, calls.PATIENCE[True])
    monkeypatch.setattr(calls.LOG, "roomy", True)
    for phase, room in (("write", calls.WRITE_ROOM), ("authmem", 384), ("answer", 384)):
        monkeypatch.setattr(calls.LOG, "phase", phase)
        assert ask()["max_tokens"] == room
    far = ask(openai.OpenAI(base_url="https://maas.qianwenaiapi.com/compatible-mode/v1", api_key="EMPTY", max_retries=5))
    assert far["timeout"] == calls.PATIENCE[False] and far["retries"] == 0


def test_long_embedding_requests_are_split_and_put_back_in_order(service):
    model, client = service
    texts = [f"text number {i}" for i in range(23)]
    got = client.embeddings.create(model="qwen3.7-text-embedding", input=texts)
    assert len(model.requests) == 3 and [d.index for d in got.data] == list(range(23)) and got.usage.total_tokens == 3
    assert all(d.embedding == pytest.approx(vector(t)) for d, t in zip(got.data, texts))
    assert len(client.embeddings.create(model="E", input="one text").data) == 1 and len(model.requests) == 4
    client.embeddings.create(model="E", input=list(range(50)))                    # 一条文本的编号，不能拆
    assert len(model.requests) == 5


@pytest.mark.parametrize("url, proxied", [("https://maas.qianwenaiapi.com/compatible-mode/v1", True), ("http://127.0.0.1:8000/v1", False), ("http://localhost:8000/v1", False), ("http://10.0.3.7:8000/v1", False)])
def test_every_client_connects_the_same_way(monkeypatch, url, proxied):
    """外网都听代理设置，本机和内网都不走代理；方法自己关掉的证书检查也会恢复"""
    import ssl
    import httpx
    monkeypatch.setattr(calls, "NET", {})
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "socks5h://127.0.0.1:1080")
    for name in ("ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    fake_openai(monkeypatch, Model())
    calls.install()
    clients = [openai.OpenAI(base_url=url, api_key="EMPTY", http_client=h) for h in (None, httpx.Client(trust_env=False), httpx.Client(verify=False, trust_env=False))]
    for c in clients:
        c.embeddings.create(model="E", input="hi")
        assert bool([t for t in c._client._mounts.values() if t]) == proxied
        assert c._client._transport._pool._ssl_context.verify_mode == ssl.CERT_REQUIRED
    assert len({id(c._client) for c in clients}) == 1


def test_other_ways_of_asking_when_a_service_refuses(monkeypatch):
    """有的服务不认关思考的开关，有的不认按结构回答：换一种写法重发，以后直接用新写法；别的报错照样抛出"""
    import httpx
    from openai.resources.chat.completions import Completions
    monkeypatch.setattr(calls, "REFUSED", set())
    seen = []
    fake_openai(monkeypatch, Model())
    plain = Completions.create

    def picky(self, **kw):
        seen.append(kw)
        body = kw.get("extra_body") or {}
        bad = "Unknown parameter: enable_thinking" if "enable_thinking" in body else "response_format json_schema is not supported" if (kw.get("response_format") or {}).get("type") == "json_schema" else "too long" if kw["messages"][0]["content"] == "long" else None
        if bad:
            raise openai.BadRequestError(bad, response=httpx.Response(400, request=httpx.Request("POST", "http://127.0.0.1:1/v1")), body=None)
        return plain(self, **kw)
    monkeypatch.setattr(Completions, "create", picky)
    calls.install()
    client = openai.OpenAI(base_url="http://127.0.0.1:1/v1", api_key="EMPTY")
    shape = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"score": {"type": "integer"}}}}}
    ask = lambda text="hi", **kw: client.chat.completions.create(model="glm-6", messages=[{"role": "user", "content": text}], **kw)
    with calls.capture() as kept:
        ask(response_format=shape)
    assert len(seen) == 3 and seen[-1]["response_format"] == {"type": "json_object"} and '"score"' in seen[-1]["messages"][-1]["content"] and not seen[-1].get("extra_body")
    assert len(kept) == 1 and kept[0]["reply"] == "B" and kept[0]["seconds"] >= 0 and kept[0]["messages"][0]["content"] == "hi"
    ask(response_format=shape)
    assert len(seen) == 4
    with pytest.raises(openai.BadRequestError):
        ask("long")


def test_each_thread_keeps_its_own_calls(service):
    from concurrent.futures import ThreadPoolExecutor
    _, client = service

    def one(i):
        with calls.capture() as kept:
            for _ in range(3):
                client.chat.completions.create(model="m", messages=[{"role": "user", "content": str(i)}])
        return [k["messages"][0]["content"] for k in kept]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(one, range(40))) == [[str(i)] * 3 for i in range(40)]
