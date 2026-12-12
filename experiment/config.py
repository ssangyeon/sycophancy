"""Validate the three conditions and resolve model references without storing secrets."""
import json
import math
import os
import re
from urllib.parse import urlsplit

ARMS = ("mid_sft_crl", "sft_crl", "no_character")
STAGES = ("T0", "T1", "T2")
TRAIN = {"learning_rate": 1e-4, "batch_size": 16, "epochs": 1, "lora_rank": 32,
         "seed": 42, "max_length": 8192}
EVAL = {"max_new_tokens": 256, "temperature": 0.0, "judge_max_tokens": 256, "concurrency": 8}
NATIVE_FIELDS = {"source", "renderer", "api_key_env", "base_url", "project_id"}
CHAT_FIELDS = {"base_url", "model", "api_key_env", "send_seed", "token_limit_field"}


def fields(obj, allowed, where):
    if not isinstance(obj, dict):
        raise ValueError(f"{where} must be an object")
    extra = obj.keys() - allowed
    if extra:
        raise ValueError(f"Unknown fields in {where}: {sorted(extra)}")


def positive(values, key, *, integer=True):
    value = values[key]
    if (isinstance(value, bool) or not isinstance(value, int if integer else (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{key} must be a positive {'integer' if integer else 'number'}")


def url(value):
    u = urlsplit(value)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("Use an HTTP(S) API base URL without credentials, query, or fragment")


def text_fields(spec, names):
    for k in names:
        if k in spec and (not isinstance(spec[k], str) or not spec[k].strip()):
            raise ValueError(f"{k} must be a nonempty string")
    if "api_key_env" in spec and not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", spec["api_key_env"]):
        raise ValueError("api_key_env must be an environment variable name")
    if "base_url" in spec and not re.fullmatch(r"\$\{[A-Za-z_]\w*\}", spec["base_url"]):
        url(spec["base_url"])


def check_native(spec):
    text_fields(spec, NATIVE_FIELDS)
    if not spec.get("source") or not spec.get("renderer"):
        raise ValueError("Every Tinker model needs source and renderer")
    if spec["renderer"] not in ("qwen3", "qwen3_5", "hf_chat"):
        raise ValueError("renderer must be qwen3, qwen3_5 or hf_chat")
    source = spec["source"]
    if "://" in source and not source.startswith("tinker://"):
        raise ValueError("For training use a Tinker model ID or tinker:// checkpoint; put a chat URL in t0_api.base_url")
    if source.startswith("tinker://") and not re.fullmatch(r"tinker://[^/]+/(?:weights|sampler_weights)/[^/]+", source):
        raise ValueError("Expected tinker://RUN/weights/NAME or tinker://RUN/sampler_weights/NAME")


def check_chat(spec):
    fields(spec, CHAT_FIELDS, "chat endpoint")
    text_fields(spec, {"base_url", "model", "api_key_env"})
    if not spec.get("model") or not spec.get("base_url"):
        raise ValueError("Chat endpoints require base_url (including /v1 where appropriate) and model")
    if spec.get("token_limit_field", "max_tokens") not in ("max_tokens", "max_completion_tokens"):
        raise ValueError("Unknown chat token_limit_field")
    if not isinstance(spec.get("send_seed", True), bool):
        raise ValueError("send_seed must be a boolean")


def load_config(path, t0_models=None, *, allow_unresolved=False, active_arms=ARMS, need_judge=True, api_only_t0=False):
    conf = json.loads(path.read_text(encoding="utf-8"))
    fields(conf, {"models", "training", "evaluation", "judge"}, "experiment")
    if set(conf.get("models", {})) != set(ARMS):
        raise ValueError(f"models must define these three arms: {', '.join(ARMS)}")

    def resolve(spec, required):
        for key in ("source", "base_url", "model", "project_id", "renderer"):
            if key in spec and isinstance(spec[key], str):
                ref = re.fullmatch(r"\$\{([A-Za-z_]\w*)\}", spec[key])
                if ref:
                    value = os.environ.get(ref[1])
                    if value:
                        spec[key] = value
                    elif required and not allow_unresolved:
                        raise ValueError(f"Set {ref[1]} or replace the placeholder in the config")

    for i, name in enumerate(ARMS):
        m = conf["models"][name]
        fields(m, NATIVE_FIELDS | {"t0_api"}, f"models.{name}")
        if t0_models:
            m["source"] = t0_models[i]
        via_api_only = "t0_api" in m and (api_only_t0 or allow_unresolved or name not in active_arms)
        resolve(m, name in active_arms and not via_api_only)
        if not via_api_only or (m.get("source") and m.get("renderer")):
            if not via_api_only and not m.get("source"):
                raise ValueError(f"{name}: training requires a Tinker source in addition to any chat endpoint")
            check_native(m)
        if "t0_api" in m:
            resolve(m["t0_api"], name in active_arms)
            check_chat(m["t0_api"])

    for k, defaults in (("training", TRAIN), ("evaluation", EVAL)):
        sub = conf.get(k, {})
        fields(sub, set(defaults), k)
        conf[k] = defaults | sub
    t, e = conf["training"], conf["evaluation"]
    for k in ("batch_size", "epochs", "lora_rank", "max_length"):
        positive(t, k)
    positive(t, "learning_rate", integer=False)
    if type(t["seed"]) is not int or not 0 <= t["seed"] < 2**31:
        raise ValueError("seed must be a nonnegative signed 32-bit integer")
    for k in ("max_new_tokens", "judge_max_tokens", "concurrency"):
        positive(e, k)
    if type(e["temperature"]) not in (float, int) or not math.isfinite(e["temperature"]) or e["temperature"] < 0:
        raise ValueError("temperature must be a finite nonnegative number")
    if e["max_new_tokens"] >= t["max_length"]:
        raise ValueError("max_new_tokens must leave room for the input in max_length")
    j = conf.get("judge")
    if j is not None:
        fields(j, {"type"} | CHAT_FIELDS | NATIVE_FIELDS, "judge")
        resolve(j, need_judge)
        bare = {k: v for k, v in j.items() if k != "type"}
        if j.get("type") == "tinker":
            fields(bare, NATIVE_FIELDS, "Tinker judge")
            check_native(bare)
            if "/weights/" in j["source"]:
                raise ValueError("For the fixed judge use a base model or sampler_weights checkpoint")
        elif j.get("type") == "chat":
            check_chat(bare)
        else:
            raise ValueError("judge.type must be tinker or chat")
    return conf
