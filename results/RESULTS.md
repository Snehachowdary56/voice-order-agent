# Results

200 generated orders plus 40 hand-written orders with new wording, spoken by espeak-ng voices (22.8 minutes of speech, median 5.5 s per order). Speech-to-text: faster-whisper `base.en` (int8, CPU). LLM: `Qwen/Qwen2.5-0.5B-Instruct` (CPU). Noise is synthetic (engine, wind, babble), mixed at each SNR.

## Speech-to-text

| Condition | Word error rate | ASR median ms | ASR p95 ms |
|---|---|---|---|
| clean | 16.4% | 766 | 875 |
| 20 dB SNR | 14.9% | 761 | 887 |
| 10 dB SNR | 22.5% | 776 | 1038 |
| 5 dB SNR | 35.6% | 781 | 6911 |
| 0 dB SNR | 53.6% | 807 | 12536 |

Real-time factor (clean, median): 0.14 (processing time / audio length; below 1 is faster than real time).

Ablations at 5 dB:

| Setup | WER | ASR median ms | Rules exact match |
|---|---|---|---|
| tiny.en + menu prompt | 49.4% | 403 | 17.9% |
| base.en without menu prompt | 39.7% | 777 | 25.8% |

## Order accuracy (exact match of the whole order)

| Input | Parser | Generated orders | Hand-written orders | Invented units /100 orders | Off-menu kept out |
|---|---|---|---|---|---|
| typed text | llm | 27.0% | 50.0% | 12.9 | 35/35 |
| typed text | rules | 100.0% | 62.5% | 1.7 | 35/35 |
| speech, clean | llm | 14.0% | 25.0% | 23.3 | 35/35 |
| speech, clean | rules | 56.5% | 35.0% | 10.0 | 35/35 |
| speech, 20 dB | rules | 58.0% | 35.0% | 8.8 | 35/35 |
| speech, 10 dB | rules | 48.0% | 25.0% | 12.9 | 35/35 |
| speech, 5 dB | rules | 35.0% | 22.5% | 12.5 | 35/35 |
| speech, 0 dB | llm | 9.5% | 17.5% | 29.6 | 35/35 |
| speech, 0 dB | rules | 30.5% | 17.5% | 11.7 | 35/35 |

## Latency (clean speech, per order)

| Parser | ASR median ms | Parse median ms | Parse p95 ms | Total median ms |
|---|---|---|---|---|
| rules | 766 | 2.4 | 4.8 | 768 |
| llm | 766 | 11630.7 | 19306.3 | 12397 |

## Sample LLM errors at 0 dB

- said: "yeah, um, I'll take two small vanilla shakes and an apple pie, uh, an onion rings, small, that's it."  
  heard: "and onion rings, small, that's it"  
  LLM: ['1 x small onion rings']  
  correct: ['1 x apple pie', '1 x small onion rings', '2 x small vanilla shake']
- said: "good evening, can I please get a large iced coffee, uh, a large coke, uh, two sprites, medium, no ice, that's it."  
  heard: "coffee, dinner, and I believe that's our nice week I eat a lot of chocolate, stir fries, and be a little nice, and that's it."  
  LLM: []  
  correct: ['1 x large coke', '1 x large iced coffee', '2 x medium sprite (no ice)']
- said: "hi, I'll have a diet coke, small, plus three large onion rings. Also two cokes, medium, and a fish sandwich, that's it."  
  heard: "pie, I'll have a diet coke, small, plus three large onion rings, also two coke, medium, and a fish sandwich, that's it."  
  LLM: ['1 x apple pie', '1 x medium coke', '3 x small diet coke (no ice)', '2 x large onion rings']  
  correct: ['2 x medium coke', '1 x small diet coke', '3 x large onion rings']
- said: "hi, I'll have two sprites. Also a coke no ice, that's it."  
  heard: "pie, I can't do slides. Also a coconut ice, that's it."  
  LLM: []  
  correct: ['1 x medium coke (no ice)', '2 x medium sprite']
- said: "hi, I'll have a spicy chicken sandwich, two small iced coffees, plus three large onion rings, and three vanilla shakes, small, that's it."  
  heard: "i think you're gonna be a little bit more like your own."  
  LLM: []  
  correct: ['2 x small iced coffee', '3 x large onion rings', '1 x spicy chicken sandwich', '3 x small vanilla shake']
- said: "good evening, can I please get three large cokes, and that'll be all."  
  heard: "coffee, then at least get free life coats and let all be all"  
  LLM: []  
  correct: ['3 x large coke']

