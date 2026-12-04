"""Build the prompt sets from open datasets.

    python scripts/build_prompts.py [--n 50]
    python scripts/build_prompts.py --n 75 --offset 50 --out data/prompts_more   # the next 75 of each set (28.11.2026)
    python scripts/build_prompts.py --n 50 --offset 125 --out data/prompts_rep --only chat mbpp gsm8k agent   # 1.12.2026,
    python scripts/build_prompts.py --n 39 --offset 125 --out data/prompts_rep --only humaneval   # prereg/qwen_bf16_rep.md

Rows are fetched as JSON from the Hugging Face dataset viewer API (only the rows used, no
full downloads); the agent system prompt comes from mini-swe-agent's SWE-bench config on
GitHub. The first N rows in dataset order are taken (after --offset rows), so the sets are reproducible. Each
line records the source, its revision and licence.

Writes data/prompts/{chat,humaneval,mbpp,gsm8k,agent}.jsonl.
"""

import argparse
import base64
import json
import urllib.parse
import urllib.request
from pathlib import Path

import jinja2
import yaml

OUT = Path(__file__).resolve().parents[1] / "data" / "prompts"
VIEWER = "https://datasets-server.huggingface.co"
MINI_SWE_AGENT = "SWE-agent/mini-swe-agent"
MINI_SWE_AGENT_REF = "04d809ceab9df28f9adaed044884180159172930"
MINI_SWE_AGENT_CONFIG = "src/minisweagent/config/benchmarks/swebench.yaml"


def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "expert-mask-research"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def revision(dataset):
    return get_json(f"https://huggingface.co/api/datasets/{dataset}")["sha"]


def rows(dataset, config, split, n, where=None, offset=0):
    query = {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": n}
    endpoint = "rows"
    if where:
        query["where"] = where
        endpoint = "filter"
    data = get_json(f"{VIEWER}/{endpoint}?{urllib.parse.urlencode(query)}")
    found = [item["row"] for item in data["rows"]]
    if len(found) < n:
        raise RuntimeError(f"{dataset}: only {len(found)} rows, wanted {n}")
    return found


def write(name, items, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{path}: {len(items)} prompts")


def user(text):
    return [{"role": "user", "content": text}]


def chat(n, offset=0):
    dataset = "OpenAssistant/oasst2"
    rev = revision(dataset)
    found = rows(dataset, "default", "validation", n, where="\"parent_id\" IS NULL AND \"lang\"='en'", offset=offset)
    return [
        {"id": f"chat/{r['message_id']}", "source": dataset, "revision": rev, "license": "Apache-2.0", "messages": user(r["text"])}
        for r in found
    ]


def humaneval(n, offset=0):
    dataset = "openai/openai_humaneval"
    rev = revision(dataset)
    found = rows(dataset, "openai_humaneval", "test", n, offset=offset)
    return [
        {
            "id": f"humaneval/{r['task_id'].split('/')[-1]}",
            "source": dataset,
            "revision": rev,
            "license": "MIT",
            "messages": user(f"Complete the following Python function.\n\n```python\n{r['prompt']}```"),
        }
        for r in found
    ]


def mbpp(n, offset=0):
    dataset = "google-research-datasets/mbpp"
    rev = revision(dataset)
    found = rows(dataset, "full", "test", n, offset=offset)
    return [
        {
            "id": f"mbpp/{r['task_id']}",
            "source": dataset,
            "revision": rev,
            "license": "CC-BY-4.0",
            "messages": user(f"{r['text']} Your code should pass these tests:\n\n" + "\n".join(r["test_list"])),
        }
        for r in found
    ]


def gsm8k(n, offset=0):
    dataset = "openai/gsm8k"
    rev = revision(dataset)
    found = rows(dataset, "main", "test", n, offset=offset)
    return [
        {"id": f"gsm8k/{offset + i}", "source": dataset, "revision": rev, "license": "MIT", "messages": user(r["question"])}
        for i, r in enumerate(found)
    ]


def agent(n, offset=0):
    url = f"https://api.github.com/repos/{MINI_SWE_AGENT}/contents/{MINI_SWE_AGENT_CONFIG}?ref={MINI_SWE_AGENT_REF}"
    config = yaml.safe_load(base64.b64decode(get_json(url)["content"]))["agent"]
    env = jinja2.Environment()
    system = env.from_string(config["system_template"]).render()
    task_template = env.from_string(config["instance_template"])

    dataset = "SWE-bench/SWE-bench_Lite"
    rev = revision(dataset)
    found = rows(dataset, "default", "test", n, offset=offset)
    return [
        {
            "id": f"agent/{r['instance_id']}",
            "source": f"{dataset} + {MINI_SWE_AGENT}@{MINI_SWE_AGENT_REF[:8]}",
            "revision": rev,
            "license": "MIT (SWE-bench and mini-swe-agent); issue texts come from each project's tracker",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": task_template.render(task=r["problem_statement"])},
            ],
        }
        for r in found
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0, help="skip this many rows of each dataset first")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--only", nargs="+", default=None, help="build only these sets")
    args = parser.parse_args()
    for name, build in (("chat", chat), ("humaneval", humaneval), ("mbpp", mbpp), ("gsm8k", gsm8k), ("agent", agent)):
        if args.only is None or name in args.only:
            write(name, build(args.n, args.offset), args.out)


if __name__ == "__main__":
    main()
