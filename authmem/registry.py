"""登记表：配置里写名字，这里找到对应的实现。"""
KINDS = ("splitter", "extractor", "loss", "identifier", "boundary", "writer")
_TABLE = {k: {} for k in KINDS}


def register(kind, name):
    if kind not in _TABLE:
        raise ValueError(f"unknown stage kind {kind!r}; choose from {KINDS}")

    def deco(cls):
        if name in _TABLE[kind]:
            raise ValueError(f"{kind} {name!r} is registered twice")
        _TABLE[kind][name] = cls
        return cls
    return deco


def create(kind, spec, **shared):
    """spec 可以是名字，也可以是 {name: ..., 其他参数}"""
    spec = {"name": spec} if isinstance(spec, str) else dict(spec)
    name = spec.pop("name")
    if name not in _TABLE[kind]:
        raise ValueError(f"no {kind} named {name!r}; available: {sorted(_TABLE[kind])}")
    return _TABLE[kind][name](**spec, **shared)


def available():
    return {k: sorted(v) for k, v in _TABLE.items()}
