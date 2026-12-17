"""build_full.py: SpecForge's five sets whole, as bench/specforge-full/*.jsonl, in the row format of bench/specforge
(the first 10 of each): GSM8K's test split (1,319; five-shot text), MT-Bench (80), HumanEval (164), MATH-500 (500), MBPP's
sanitized test split (257): 2,320 prompts. The prompts are built as SpecForge's benchmarks build them
(sgl-project/SpecForge, benchmarks/benchmarker/*.py at 995cf76); the first rows must equal bench/specforge's.
Sources, into SRC (run.py then takes them with --prompts specforge-full):
  curl -L -o SRC/gsm8k_test.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
  curl -L -o SRC/mtbench_question.jsonl https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl
  hf download HuggingFaceH4/MATH-500 --repo-type dataset --local-dir SRC/MATH-500
  hf download google-research-datasets/mbpp --repo-type dataset --local-dir SRC/mbpp
  hf download openai/openai_humaneval --repo-type dataset --local-dir SRC/openai_humaneval
  python bench/build_full.py SRC        (needs pyarrow)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    import pyarrow.parquet as pq
    src, out = sys.argv[1], os.path.join(HERE, "specforge-full")
    rj = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
    have = {s: rj(os.path.join(HERE, "specforge", s + ".jsonl")) for s in ("gsm8k", "humaneval", "math500", "mbpp", "mtbench")}
    sets = {}
    g = rj(os.path.join(src, "gsm8k_test.jsonl"))
    one = lambda i, ans: "Question: " + g[i]["question"] + "\nAnswer:" + (" " + g[i]["answer"] if ans else "")  # noqa: E731
    few = "".join(one(i, True) + "\n\n" for i in range(5))  # (the first five, with their answers, before every question)
    sets["gsm8k"] = [{"id": f"gsm8k-{i}", "raw": few + one(i, False), "max_new": 512, "stop": ["Question", "Assistant:", "<|separator|>"]}
                     for i in range(len(g))]
    h = pq.read_table(os.path.join(src, "openai_humaneval", "openai_humaneval", "test-00000-of-00001.parquet")).to_pylist()
    sets["humaneval"] = [{"id": f"humaneval-{i}", "turns": [q["prompt"]], "max_new": 1024} for i, q in enumerate(h)]
    m = rj(os.path.join(src, "MATH-500", "test.jsonl"))
    sets["math500"] = [{"id": f"math500-{i}", "turns": [q["problem"]], "max_new": 2048} for i, q in enumerate(m)]
    b = pq.read_table(os.path.join(src, "mbpp", "sanitized", "test-00000-of-00001.parquet")).to_pylist()
    sets["mbpp"] = [{"id": f"mbpp-{i}", "turns": ["You are an expert Python programmer, and here is your task: "
                                                  f"{q['prompt']} Your code should pass these tests:\n\n" + "\n".join(q["test_list"]) + "\n\n[BEGIN]\n"],
                     "max_new": 2048, "stop": ["[DONE]"]} for i, q in enumerate(b)]
    t = rj(os.path.join(src, "mtbench_question.jsonl"))
    sets["mtbench"] = [{"id": f"mtbench-{q['question_id']}", "system": have["mtbench"][0]["system"], "turns": q["turns"], "max_new": 2048}
                       for q in t]
    os.makedirs(out, exist_ok=True)
    for s, rows in sets.items():
        if rows[:len(have[s])] != have[s]:
            sys.exit(f"{s}: the first {len(have[s])} rows are not bench/specforge's")
        open(os.path.join(out, s + ".jsonl"), "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{s}: {len(rows)} prompts")


if __name__ == "__main__":
    main()
