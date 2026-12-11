import argparse
import random
import time
from dataclasses import dataclass

from datasets import load_dataset

from koriander.pipeline import KorianderPipeline
from koriander.stage3_grounding import normalize_de_street_display

DEEPPARSE_TO_FIELD = {
    "StreetNumber": "house_number",
    "StreetName": "street",
    "Unit": "unit",
    "Municipality": "city",
    "PostalCode": "postal_code",
}


@dataclass
class EvalCase:
    raw_input: str
    expected: dict[str, str | None]
    is_noisy: bool


def build_eval_cases(limit: int, seed: int = 42) -> list[EvalCase]:
    rng = random.Random(seed)
    ds = load_dataset("deepparse/worldwide-addresses", "de", split="train", streaming=True)
    cases: list[EvalCase] = []

    for idx, row in enumerate(ds):
        if idx >= limit:
            break
        raw_addr = row["Address"]
        tokens: list[str] = raw_addr.split() if isinstance(raw_addr, str) else list(raw_addr)
        tags: list[str] = list(row["Tags"])

        buckets: dict[str, list[str]] = {}
        for tok, tag in zip(tokens, tags, strict=False):
            field = DEEPPARSE_TO_FIELD.get(tag)
            if field:
                buckets.setdefault(field, []).append(tok)

        expected: dict[str, str | None] = {
            "recipient_or_co": None,
            "street": normalize_de_street_display(" ".join(buckets["street"]))
            if "street" in buckets
            else None,
            "house_number": " ".join(buckets["house_number"])
            if "house_number" in buckets
            else None,
            "postal_code": " ".join(buckets["postal_code"]) if "postal_code" in buckets else None,
            "city": " ".join(buckets["city"]) if "city" in buckets else None,
        }

        text = " ".join(tokens)
        is_noisy = idx % 3 == 0
        if is_noisy:
            co_name = rng.choice(["Bavaria Logistik GmbH", "Alpenwerk AG", "Nordstern KG"])
            expected["recipient_or_co"] = co_name
            text = f"Beleg #2026-{100 + idx}\nc/o {co_name}\n{text}\nTel: +49 89 555012"

        cases.append(EvalCase(raw_input=text, expected=expected, is_noisy=is_noisy))

    return cases


def norm_val(val: str | None) -> str:
    return (val or "").strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Koriander on German addresses.")
    parser.add_argument("--limit", type=int, default=50, help="Number of German samples to score")
    args = parser.parse_args()

    cases = build_eval_cases(limit=args.limit)
    fields = ["recipient_or_co", "street", "house_number", "postal_code", "city"]
    correct = dict.fromkeys(fields, 0)
    total = dict.fromkeys(fields, 0)

    pipe = KorianderPipeline()
    latencies_ms: list[float] = []

    try:
        for case in cases:
            t0 = time.perf_counter()
            pred = pipe.parse(case.raw_input)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_dict = pred.model_dump()

            for field in fields:
                exp = case.expected[field]
                if exp is None:
                    continue
                total[field] += 1
                if norm_val(pred_dict.get(field)) == norm_val(exp):
                    correct[field] += 1
    finally:
        pipe.close()

    print(
        f"\nEvaluated {len(cases)} German addresses (avg latency: {sum(latencies_ms) / len(latencies_ms):.1f} ms/addr)"
    )
    for field in fields:
        if total[field] > 0:
            acc = (correct[field] / total[field]) * 100.0
            print(f"  {field:<16}: {correct[field]:>3}/{total[field]:<3} ({acc:5.1f}%)")


if __name__ == "__main__":
    main()
