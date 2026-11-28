"""The voice ordering agent: audio in, confirmed order out, with timing for every step."""
import time
from dataclasses import dataclass, field

from . import guard, llm, rules


@dataclass
class Result:
    transcript: str
    lines: list
    unavailable: list
    issues: list
    reply: str
    timings_ms: dict = field(default_factory=dict)
    parser: str = ""
    json_ok: bool = True


class VoiceOrderAgent:
    """asr: callable(audio) -> text. parser: "rules" or "llm" (needs generate)."""

    def __init__(self, asr=None, parser="rules", generate=None):
        self.asr = asr
        self.parser = parser
        self.generate = generate
        if parser == "llm" and generate is None:
            raise ValueError("the llm parser needs a generate function")

    def understand(self, transcript):
        t0 = time.perf_counter()
        json_ok = True
        if self.parser == "llm":
            raw, unavailable, json_ok = llm.parse(transcript, self.generate)
        else:
            raw, unavailable = rules.parse(transcript)
        lines, issues, dropped = guard.validate(raw)
        unavailable = sorted(set(unavailable) | set(dropped))
        parse_ms = (time.perf_counter() - t0) * 1000
        return lines, unavailable, issues, json_ok, parse_ms

    def handle_text(self, transcript):
        lines, unavailable, issues, json_ok, parse_ms = self.understand(transcript)
        return Result(transcript, lines, unavailable, issues, guard.confirmation(lines, unavailable),
                      {"asr": 0.0, "parse": parse_ms, "total": parse_ms}, self.parser, json_ok)

    def handle_audio(self, audio):
        t0 = time.perf_counter()
        transcript = self.asr(audio)
        asr_ms = (time.perf_counter() - t0) * 1000
        res = self.handle_text(transcript)
        res.timings_ms = {"asr": asr_ms, "parse": res.timings_ms["parse"],
                          "total": asr_ms + res.timings_ms["parse"]}
        return res
