"""LLM order parser: the model reads the transcript and returns the order as JSON.

The model never writes to the order directly. Its JSON goes through
guard.validate, which drops anything that is not on the menu, so a
hallucinated item cannot reach the customer's receipt.

The backend is pluggable. In CI we run a small open model (Qwen2.5 Instruct)
on CPU with Hugging Face transformers, so no API key is needed.
"""
import json
import re

from .menu import menu_text

SYSTEM = f"""You take drive-thru orders. Convert what the customer said into JSON.

Menu:
{menu_text()}

Rules:
- Output only JSON: {{"items": [{{"item": "...", "size": "...", "qty": 1, "mods": []}}], "unavailable": []}}
- Use exact menu names. Use null for size if the customer did not say one.
- Put anything not on the menu in "unavailable" (do not add it to items).
- Apply corrections: "actually, make the fries large" changes the fries; "actually, no coke" removes the coke.
- Ignore filler words like uh, um, please, thanks."""

EXAMPLES = [
    ("hi can I get two cheeseburgers no pickles and a large coke please",
     {"items": [{"item": "cheeseburger", "size": None, "qty": 2, "mods": ["no pickles"]},
                {"item": "coke", "size": "large", "qty": 1, "mods": []}], "unavailable": []}),
    ("let me get a ten piece nuggets, a pizza and a small sprite. actually make the sprite medium",
     {"items": [{"item": "chicken nuggets", "size": "10 piece", "qty": 1, "mods": []},
                {"item": "sprite", "size": "medium", "qty": 1, "mods": []}], "unavailable": ["pizza"]}),
]


def build_messages(transcript):
    msgs = [{"role": "system", "content": SYSTEM}]
    for said, out in EXAMPLES:
        msgs.append({"role": "user", "content": said})
        msgs.append({"role": "assistant", "content": json.dumps(out)})
    msgs.append({"role": "user", "content": transcript})
    return msgs


def extract_json(text):
    """Pull the first JSON object out of the model's reply; tolerate extra text around it."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    blob = m.group(0)
    for candidate in (blob, blob[: blob.rfind("}") + 1]):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def parse(transcript, generate):
    """generate(messages) -> str. Returns (raw_lines, unavailable, ok_json)."""
    reply = generate(build_messages(transcript))
    data = extract_json(reply)
    if not isinstance(data, dict):
        return [], [], False
    items = data.get("items") or []
    items = [it for it in items if isinstance(it, dict)]
    unavailable = [str(u) for u in (data.get("unavailable") or [])]
    return items, unavailable, True


class HFGenerator:
    """Greedy decoding with a local Hugging Face chat model (CPU is fine for small models)."""

    def __init__(self, model_id="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=160):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.model_id = model_id

    def __call__(self, messages):
        import torch

        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
