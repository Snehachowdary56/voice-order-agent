"""End-to-end evaluation: speak each order, add drive-thru noise, transcribe, parse, score.

Runs in GitHub Actions (needs espeak-ng, faster-whisper and transformers; downloads
the Whisper and Qwen models). Writes results/results.json and results/RESULTS.md.

    python scripts/evaluate.py --n 300 --llm Qwen/Qwen2.5-0.5B-Instruct
"""
import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from voiceorder import audio, guard, heldout, llm, rules  # noqa: E402
from voiceorder.generate import make_dataset  # noqa: E402
from voiceorder.order import exact_match, invented_items, unit_scores  # noqa: E402
from voiceorder.textnorm import word_error_rate  # noqa: E402

NOISES = ["engine", "wind", "babble"]


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def parse_with(parser, text, generate):
    t0 = time.perf_counter()
    json_ok = True
    if parser == "llm":
        raw, unavailable, json_ok = llm.parse(text, generate)
    else:
        raw, unavailable = rules.parse(text)
    lines, _, dropped = guard.validate(raw)
    ms = (time.perf_counter() - t0) * 1000
    return lines, sorted(set(unavailable) | set(dropped)), json_ok, ms


def score_rows(rows):
    """rows: dicts with pred, gold, unavailable_gold, unavailable_pred, json_ok."""
    n = len(rows)
    em = sum(exact_match(r["pred"], r["gold"]) for r in rows) / n
    f1 = statistics.mean(unit_scores(r["pred"], r["gold"])[2] for r in rows)
    invented = sum(invented_items(r["pred"], r["gold"]) for r in rows)
    asked = [r for r in rows if r["unavailable_gold"]]
    refused = sum(not any(u in " ".join(x.item for x in r["pred"]) for u in r["unavailable_gold"])
                  for r in asked)
    told = sum(any(u.rstrip("s") in " ".join(r["unavailable_pred"]).lower() for u in r["unavailable_gold"])
               for r in asked)
    return {"orders": n, "exact_match": em, "unit_f1": f1, "invented_units_per_100": 100 * invented / n,
            "offmenu_requests": len(asked), "offmenu_kept_out": refused, "offmenu_told_customer": told,
            "json_ok": sum(r["json_ok"] for r in rows) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--snrs", default="20,10,5,0")
    ap.add_argument("--asr", default="base.en")
    ap.add_argument("--asr-ablation", default="tiny.en")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--llm-conditions", default="text,clean,10,0")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    from voiceorder.asr import WhisperASR

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    synth = [dict(d, set="synthetic") for d in make_dataset(args.n, seed=args.seed)]
    held = [dict(d, set="heldout") for d in heldout.load()]
    orders = synth + held
    rng = np.random.default_rng(args.seed)
    prng = random.Random(args.seed)
    snrs = [int(s) for s in args.snrs.split(",")]
    llm_conditions = set(args.llm_conditions.split(","))

    # 1) Speak every order with a rotating set of voices and speeds.
    t0 = time.time()
    for i, o in enumerate(orders):
        o["voice"] = audio.VOICES[i % len(audio.VOICES)]
        o["speed"] = prng.randint(145, 185)
        o["speech"] = audio.tts(o["text"], o["voice"], o["speed"])
        o["noise_kind"] = NOISES[i % len(NOISES)]
    durations = [len(o["speech"]) / audio.SR for o in orders]
    print(f"TTS: {len(orders)} orders, {sum(durations) / 60:.1f} min of speech, {time.time() - t0:.0f}s", flush=True)

    # 2) Build each noisy condition (same noise kind per order across SNRs).
    conditions = {"clean": {o["id"]: o["speech"] for o in orders}}
    for snr in snrs:
        cond = {}
        for i, o in enumerate(orders):
            n = len(o["speech"])
            others = [orders[(i + k) % len(orders)]["speech"] for k in (7, 19, 31)]
            noise = audio.make_noise(o["noise_kind"], n, rng, others)
            mixed = audio.mix_at_snr(o["speech"], noise, snr)
            cond[o["id"]] = mixed
        conditions[str(snr)] = cond

    # 3) Speech-to-text for every condition.
    asr = WhisperASR(args.asr, use_prompt=True)
    by_id = {o["id"]: o for o in orders}
    transcripts, asr_ms, wers = defaultdict(dict), defaultdict(list), defaultdict(list)
    asr(np.zeros(audio.SR, dtype=np.float32))  # warm up
    for cname, cond in conditions.items():
        t1 = time.time()
        for oid, x in cond.items():
            s = time.perf_counter()
            text = asr(x)
            asr_ms[cname].append((time.perf_counter() - s) * 1000)
            transcripts[cname][oid] = text
            wers[cname].append(word_error_rate(by_id[oid]["text"], text))
        print(f"ASR {cname}: WER {statistics.mean(wers[cname]):.3f}, {time.time() - t1:.0f}s", flush=True)

    # ASR ablations on the 5 dB condition: smaller model, and no menu prompt.
    ablation = {}
    abl_cond = "5" if "5" in conditions else list(conditions)[-1]
    for label, model, prompt in [(f"{args.asr_ablation} + menu prompt", args.asr_ablation, True),
                                 (f"{args.asr} without menu prompt", args.asr, False)]:
        a = WhisperASR(model, use_prompt=prompt)
        a(np.zeros(audio.SR, dtype=np.float32))
        ws, ms, ems = [], [], []
        for oid, x in conditions[abl_cond].items():
            s = time.perf_counter()
            text = a(x)
            ms.append((time.perf_counter() - s) * 1000)
            ws.append(word_error_rate(by_id[oid]["text"], text))
            lines, _, _, _ = parse_with("rules", text, None)
            ems.append(exact_match(lines, by_id[oid]["gold"]))
        ablation[label] = {"wer": statistics.mean(ws), "asr_ms_median": pct(ms, 50),
                           "rules_exact_match": statistics.mean(ems)}
        print(f"ablation {label}: {ablation[label]}", flush=True)

    # 4) Parse: rules everywhere, LLM on the chosen conditions.
    gen = llm.HFGenerator(args.llm)
    gen(llm.build_messages("a cheeseburger"))  # warm up
    sources = {"text": {o["id"]: o["text"] for o in orders}}
    sources.update(transcripts)
    results, latency, samples = {}, {}, []
    for cname, texts in sources.items():
        for parser in ("rules", "llm"):
            if parser == "llm" and cname not in llm_conditions:
                continue
            rows, pms = defaultdict(list), []
            t1 = time.time()
            for k, (oid, text) in enumerate(texts.items()):
                o = by_id[oid]
                if parser == "llm" and k % 60 == 0:
                    print(f"  llm {cname}: {k}/{len(texts)} after {time.time() - t1:.0f}s", flush=True)
                pred, unav, ok, ms = parse_with(parser, text, gen if parser == "llm" else None)
                pms.append(ms)
                row = {"pred": pred, "gold": o["gold"], "unavailable_gold": o["unavailable"],
                       "unavailable_pred": unav, "json_ok": ok}
                rows[o["set"]].append(row)
                if parser == "llm" and cname in ("0",) and not exact_match(pred, o["gold"]) and len(samples) < 12:
                    samples.append({"condition": cname, "said": o["text"], "heard": text,
                                    "llm_order": [x.describe() for x in pred],
                                    "gold": [x.describe() for x in o["gold"]]})
            for set_name, rs in rows.items():
                results[f"{cname}|{parser}|{set_name}"] = score_rows(rs)
            latency[f"{cname}|{parser}"] = {"parse_ms_median": pct(pms, 50), "parse_ms_p95": pct(pms, 95)}
            print(f"parse {cname} {parser}: {time.time() - t1:.0f}s "
                  + " ".join(f"{k}={v['exact_match']:.3f}" for k, v in results.items()
                             if k.startswith(f"{cname}|{parser}|")), flush=True)

    # 5) End-to-end latency (ASR + parse), per order, clean condition.
    e2e = {}
    for parser in ("rules", "llm"):
        key = f"clean|{parser}"
        if key not in latency:
            continue
        asr_list = asr_ms["clean"]
        parse_med = latency[key]["parse_ms_median"]
        e2e[parser] = {"asr_ms_median": pct(asr_list, 50), "asr_ms_p95": pct(asr_list, 95),
                       "parse_ms_median": parse_med, "parse_ms_p95": latency[key]["parse_ms_p95"],
                       "total_ms_median_approx": pct(asr_list, 50) + parse_med}

    summary = {
        "orders": {"synthetic": len(synth), "heldout": len(held)},
        "speech_minutes": sum(durations) / 60, "audio_seconds_median": pct(durations, 50),
        "asr_model": args.asr, "llm_model": args.llm, "snr_db": snrs,
        "wer": {c: statistics.mean(w) for c, w in wers.items()},
        "asr_ms": {c: {"median": pct(v, 50), "p95": pct(v, 95)} for c, v in asr_ms.items()},
        "real_time_factor_clean": pct(asr_ms["clean"], 50) / 1000 / pct(durations, 50),
        "asr_ablation_condition_db": abl_cond, "asr_ablation": ablation,
        "parsing": results, "parse_latency": latency, "end_to_end": e2e, "llm_error_samples": samples,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    md = render(summary)
    (out / "RESULTS.md").write_text(md)
    print("=====RESULTS.md=====")
    print(md)
    print("=====results.json=====")
    print(json.dumps(summary, indent=2))


def render(s):
    L = ["# Results", "",
         f"{s['orders']['synthetic']} generated orders plus {s['orders']['heldout']} hand-written orders with new "
         f"wording, spoken by espeak-ng voices ({s['speech_minutes']:.1f} minutes of speech, median "
         f"{s['audio_seconds_median']:.1f} s per order). Speech-to-text: faster-whisper `{s['asr_model']}` (int8, CPU). "
         f"LLM: `{s['llm_model']}` (CPU). Noise is synthetic (engine, wind, babble), mixed at each SNR.", "",
         "## Speech-to-text", "", "| Condition | Word error rate | ASR median ms | ASR p95 ms |", "|---|---|---|---|"]
    for c in s["wer"]:
        name = "clean" if c == "clean" else f"{c} dB SNR"
        L.append(f"| {name} | {s['wer'][c]:.1%} | {s['asr_ms'][c]['median']:.0f} | {s['asr_ms'][c]['p95']:.0f} |")
    L += ["", f"Real-time factor (clean, median): {s['real_time_factor_clean']:.2f} "
              "(processing time / audio length; below 1 is faster than real time).", "",
          f"Ablations at {s['asr_ablation_condition_db']} dB:", "",
          "| Setup | WER | ASR median ms | Rules exact match |", "|---|---|---|---|"]
    for k, v in s["asr_ablation"].items():
        L.append(f"| {k} | {v['wer']:.1%} | {v['asr_ms_median']:.0f} | {v['rules_exact_match']:.1%} |")
    L += ["", "## Order accuracy (exact match of the whole order)", "",
          "| Input | Parser | Generated orders | Hand-written orders | Invented units /100 orders | Off-menu kept out |",
          "|---|---|---|---|---|---|"]
    keys = sorted({k.rsplit("|", 1)[0] for k in s["parsing"]},
                  key=lambda k: (["text", "clean", "20", "10", "5", "0"].index(k.split("|")[0]), k))
    for k in keys:
        c, p = k.split("|")
        syn, held = s["parsing"].get(f"{k}|synthetic"), s["parsing"].get(f"{k}|heldout")
        name = {"text": "typed text", "clean": "speech, clean"}.get(c, f"speech, {c} dB")
        inv = (syn["invented_units_per_100"] * syn["orders"] + held["invented_units_per_100"] * held["orders"]) / (
            syn["orders"] + held["orders"])
        kept = syn["offmenu_kept_out"] + held["offmenu_kept_out"]
        asked = syn["offmenu_requests"] + held["offmenu_requests"]
        L.append(f"| {name} | {p} | {syn['exact_match']:.1%} | {held['exact_match']:.1%} | {inv:.1f} | {kept}/{asked} |")
    L += ["", "## Latency (clean speech, per order)", "", "| Parser | ASR median ms | Parse median ms | Parse p95 ms | Total median ms |",
          "|---|---|---|---|---|"]
    for p, v in s["end_to_end"].items():
        L.append(f"| {p} | {v['asr_ms_median']:.0f} | {v['parse_ms_median']:.1f} | {v['parse_ms_p95']:.1f} | "
                 f"{v['total_ms_median_approx']:.0f} |")
    if s["llm_error_samples"]:
        L += ["", "## Sample LLM errors at 0 dB", ""]
        for e in s["llm_error_samples"][:6]:
            L.append(f"- said: \"{e['said']}\"  \n  heard: \"{e['heard']}\"  \n  LLM: {e['llm_order']}  \n  correct: {e['gold']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
