#!/usr/bin/env python3
"""对比两份 eval_reasoner.py 的结果（GPU 参考侧 vs NPU 侧）。

产出：
  * 每个 case 的 exact match / 归一化编辑相似度 / token F1
  * 汇总平均分，作为精度报告里 "NPU vs GPU" 的量化结论
  * 可选 --published 传入模型卡/技术报告数值（JSON），一并打印成对照表

用法：
  python scripts/compare_results.py --reference results/gpu.json \
      --candidate results/npu.json --output results/compare.json
"""

import argparse
import difflib
import json
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokens(text):
    return TOKEN_RE.findall((text or "").lower())


def token_f1(a, b):
    ta, tb = Counter(tokens(a)), Counter(tokens(b))
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(tb.values())
    recall = overlap / sum(ta.values())
    return 2 * precision * recall / (precision + recall)


def char_sim(a, b):
    return difflib.SequenceMatcher(None, a or "", b or "").ratio()


def index_by_id(run):
    return {c["id"]: c for c in run.get("cases", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="GPU 参考侧结果 json")
    ap.add_argument("--candidate", required=True, help="NPU 侧结果 json")
    ap.add_argument("--output", required=True)
    ap.add_argument("--published", default=None, help="模型卡/技术报告数值 json（可选）")
    args = ap.parse_args()

    with open(args.reference) as f:
        ref = json.load(f)
    with open(args.candidate) as f:
        cand = json.load(f)

    ref_cases, cand_cases = index_by_id(ref), index_by_id(cand)
    rows = []
    for cid, rc in ref_cases.items():
        cc = cand_cases.get(cid)
        if cc is None:
            rows.append({"id": cid, "status": "missing_in_candidate"})
            continue
        rows.append(
            {
                "id": cid,
                "modality": rc.get("modality"),
                "exact_match": rc["output"].strip() == cc["output"].strip(),
                "char_similarity": round(char_sim(rc["output"], cc["output"]), 4),
                "token_f1": round(token_f1(rc["output"], cc["output"]), 4),
                "ref_latency_s": rc.get("latency_s"),
                "cand_latency_s": cc.get("latency_s"),
                "ref_chars": len(rc["output"]),
                "cand_chars": len(cc["output"]),
                "ref_output": rc["output"],
                "cand_output": cc["output"],
            }
        )

    scored = [r for r in rows if "char_similarity" in r]
    summary = {
        "reference_tag": ref.get("tag"),
        "candidate_tag": cand.get("tag"),
        "reference_fingerprint": ref.get("fingerprint"),
        "candidate_fingerprint": cand.get("fingerprint"),
        "num_cases": len(rows),
        "num_scored": len(scored),
        "exact_match_rate": round(
            sum(1 for r in scored if r["exact_match"]) / len(scored), 4
        )
        if scored
        else None,
        "mean_char_similarity": round(
            sum(r["char_similarity"] for r in scored) / len(scored), 4
        )
        if scored
        else None,
        "mean_token_f1": round(sum(r["token_f1"] for r in scored) / len(scored), 4)
        if scored
        else None,
    }

    out = {"summary": summary, "rows": rows}
    if args.published:
        with open(args.published) as f:
            out["published"] = json.load(f)

    with open(args.output, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[write] {args.output}")


if __name__ == "__main__":
    main()
