# Voice Order Agent

A small drive-thru voice ordering agent: **speech in, confirmed order out**, measured end to end.

```
customer audio ──► speech-to-text ──► order parser ──► menu guardrails ──► confirmation
                  (faster-whisper)   (LLM or rules)    (no invented items)
```

The question this project answers: **how accurate and how fast is the whole pipeline, and what happens when the drive-thru gets noisy?**

## What it does

- **Speech-to-text:** faster-whisper (`base.en`, int8 on CPU), given the menu words as a prompt so it spells them right.
- **Order understanding, two ways:**
  - **LLM parser:** a small open model (Qwen2.5 0.5B Instruct, on CPU, no API key) reads the transcript and returns the order as JSON, using a prompt with the menu, rules and two examples.
  - **Rule parser:** a fast, predictable baseline that finds menu items (allowing small speech-to-text misspellings), quantities, sizes, modifiers and corrections like "actually, make the fries large".
- **Guardrails:** whatever a parser proposes is checked against the menu. Unknown items are dropped and reported to the customer ("Sorry, we don't have pizza"), near-miss names are repaired, wrong sizes fall back to the default, and modifiers that don't apply are removed. The agent can never put an item on the order that the restaurant doesn't sell.
- **Timing:** every request records speech-to-text, parsing and total time in milliseconds.

## How it is tested

- **Orders:** generated orders (1–4 items, quantities, sizes, modifiers, filler words, off-menu requests, mid-order corrections) **plus 40 hand-written orders** with wording the generator never uses ("hold the pickles", "make that three", "scratch that").
- **Speech:** every order is spoken by espeak-ng with 8 rotating voices and speeds of 145–185 words per minute.
- **Noise:** each order gets drive-thru style noise (engine idle, wind, or other customers talking), mixed at 20, 10, 5 and 0 dB SNR. The mixing hits the target SNR to within 0.01 dB (unit-tested).
- **Scoring:**
  - exact match of the whole order;
  - per-unit F1;
  - word error rate;
  - **invented units** (items the customer never asked for);
  - whether off-menu requests were kept out of the order.
- **Latency:** median and 95th percentile for each stage.

## Results

Full tables: [results/RESULTS.md](results/RESULTS.md), produced by the `speech evaluation` GitHub Actions workflow on a CPU runner.

**Test set:** 240 spoken orders, 22.8 minutes of speech: 200 generated orders and 40 hand-written ones.

| | Clean speech | 10 dB noise | 0 dB noise |
|---|---|---|---|
| Speech-to-text word error rate | 16.4% | 22.5% | 53.6% |
| Whole order exactly right (rule parser, generated orders) | 56.5% | 48.0% | 30.5% |
| Off-menu requests kept off the order | 35/35 | 35/35 | 35/35 |

**What I learned:**

- **Speed: speech-to-text dominates.** Whisper `base.en` took a median **766 ms** per order, at a real-time factor of 0.14 (7 times faster than the audio). The rule parser added only **2.4 ms**, for about **0.77 s** in total.
- **The small LLM was slower and less accurate on CPU.** Qwen2.5 0.5B took about **12 s** per order and got **14%** of clean spoken orders fully right, against **56.5%** for the rules. That's why the rules plus guardrails are the default. A larger or hosted model, or constrained JSON decoding, is the next thing to try.
- **Noise hurts fast.** Below 10 dB, word errors climb from 22% to 54%, and slow outliers appear (95th percentile of 12.5 s at 0 dB).
- **Prompting Whisper with the menu helps.** At 5 dB it cut word errors from 39.7% to 35.6%. But it sometimes inserts a menu word at the start of a quiet clip ("pie, I'll have…").
- **`tiny.en` halves the speech-to-text time** (403 ms instead of about 780 ms), but word errors rise to 49% at 5 dB.
- **The guardrails worked for off-menu items:** no pizza, burrito or taco ever reached an order. Misheard menu items are the remaining error: 10 units per 100 orders on clean speech were items the customer never asked for, often from a misheard word.
- **New wording is harder.** On the 40 hand-written orders ("hold the pickles", "make that three"), the rules scored 62.5% on typed text, down from 100%. That's the case for an LLM, once it's fast and accurate enough.

## Honest limits

- The voices are text-to-speech and the noise is synthetic, so this is not real drive-thru audio. Real customers have accents, cross-talk and car speakers that are harder than this.
- The rule parser was written against the same order templates the generator uses, so its score on generated text is optimistic. The hand-written set is the fairer test of new wording.
- Timing is batch processing on a shared CI CPU, not a streaming system on production hardware.

## Run it

```bash
pip install -r requirements.txt      # plus: sudo apt-get install espeak-ng
pytest -q                            # unit tests, no models needed
python scripts/evaluate.py --n 200   # full evaluation (downloads Whisper and Qwen)
```

```python
from voiceorder.agent import VoiceOrderAgent
from voiceorder.asr import WhisperASR
from voiceorder import audio

agent = VoiceOrderAgent(asr=WhisperASR("base.en"), parser="rules")
result = agent.handle_audio(audio.read_wav("order.wav"))
print(result.reply)        # "I have 2 x cheeseburger (no pickles), 1 x large coke. Anything else?"
print(result.timings_ms)   # {"asr": ..., "parse": ..., "total": ...}
```

## Layout

| Path | What it is |
|---|---|
| `voiceorder/menu.py` | menu items, sizes, modifiers, aliases |
| `voiceorder/generate.py` | synthetic orders with the correct answer |
| `voiceorder/rules.py` | rule-based parser |
| `voiceorder/llm.py` | LLM parser (prompt, JSON extraction, Hugging Face backend) |
| `voiceorder/guard.py` | menu guardrails and the confirmation message |
| `voiceorder/audio.py` | text-to-speech, noise, SNR mixing |
| `voiceorder/asr.py` | faster-whisper speech-to-text |
| `voiceorder/agent.py` | the agent: audio → transcript → order, with timings |
| `scripts/evaluate.py` | full evaluation |
| `data/heldout_orders.json` | 40 hand-written test orders |
