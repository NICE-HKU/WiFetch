"""Measure mode-P answer latency for one option-letter token followed by EOS."""
import csv
import gc
import json

import torch
from PIL import Image

from measure_pipeline import QUESTION, stats
from vlm_common import E0, load_engine, now


@torch.no_grad()
def measure(model):
    eng = load_engine(model)
    images = [Image.open(E0 / "test_images" / f"view{k}.jpg") for k in range(1, 7)]
    features = []
    for image in images:
        pixels = eng.preprocess(image, 448)
        features.append(eng.encode_tensors(*(pixels if isinstance(pixels, tuple) else (pixels,))))
    segments = eng.build_segments([f"UAV-{k}" for k in range(1, 7)], features, QUESTION)
    options = list("ABCDE")
    candidates = [(token, letter) for letter, tokens in zip(options, eng.option_token_ids(options)) for token in tokens]
    token_ids = [token for token, _ in candidates]
    eos_id = eng.tok.eos_token_id
    samples = []
    for repetition in range(-3, 20):
        state = eng.new_cache()
        for segment in segments[:-1]:
            eng.prefill(state, segment)
        start = now()
        hidden = eng.prefill(state, segments[-1])
        question_s = now() - start
        logits = eng.lm_head(hidden.to(eng.lm_head.weight.dtype))
        letter_id, letter = candidates[int(logits[0, token_ids].argmax())]
        start = now()
        hidden = eng._step(state, letter_id)
        logits = eng.lm_head(hidden.to(eng.lm_head.weight.dtype))
        # The short-answer grammar permits only EOS after the option letter.
        eos_logit = float(logits[0, eos_id])
        decode_s = now() - start
        if repetition >= 0:
            samples.append(dict(model=model, res=448, views=6, repetition=repetition,
                                answer=letter, letter_token_id=letter_id, eos_token_id=eos_id,
                                generated_tokens=2, decode_steps=1, question_ms=question_s * 1e3,
                                decode_ms=decode_s * 1e3, h_ms=(question_s + decode_s) * 1e3))
        del state
    summary = dict(model=model, res=448, mode="P", stage="h_short", views=6,
                   generated_tokens=2, decode_steps=1, **stats([r["h_ms"] / 1e3 for r in samples]))
    print(json.dumps(summary), flush=True)
    del eng, features, segments, hidden, logits
    gc.collect()
    torch.cuda.empty_cache()
    return samples, summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    samples, summaries = [], []
    for model in ("qwen3vl2b", "qwen3vl8b-nf4"):
        model_samples, summary = measure(model)
        samples.extend(model_samples)
        summaries.append(summary)
        write_csv(E0 / "results" / "short_answer_samples.csv", samples)
        write_csv(E0 / "results" / "short_answer_timing.csv", summaries)
