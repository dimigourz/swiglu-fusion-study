#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"

export VLLM_ENABLE_V1_MULTIPROCESSING=0
export TOKENIZERS_PARALLELISM=false

nvidia-smi
df -h . /root
free -h
mkdir -p scaling_results

python - <<'PY'
from pathlib import Path

s = Path("full_graph_test.py").read_text()
changes = [
    ('import sys', 'import sys\nimport os'),
    ('MODEL = "Qwen/Qwen2.5-3B-Instruct"', 'MODEL = os.environ["TEST_MODEL"]'),
    ('gpu_memory_utilization=0.60', 'gpu_memory_utilization=0.85'),
    ('"mlp_hash": after["mlp"],',
     '"mlp_hash": after["mlp"],\n'
     '    "all_hash": after["all"],\n'
     '    "model": MODEL,'),
    ('"full_graph_" + MODE + ".json"',
     'os.environ["RESULT_PREFIX"] + "_" + MODE + ".json"')
]
for old, new in changes:
    assert old in s, f"Missing expected source: {old}"
    s = s.replace(old, new, 1)

Path("scaling_test.py").write_text(s)
PY

python -m py_compile scaling_test.py

# Two rounds per model, with reversed process order.
for SIZE in 7B 14B
do
    export TEST_MODEL="Qwen/Qwen2.5-${SIZE}-Instruct"

    for ROUND in 1 2
    do
        export RESULT_PREFIX="scaling_results/${SIZE}_round${ROUND}"

        if [ "$ROUND" = "1" ]; then
            METHODS="native ours"
        else
            METHODS="ours native"
        fi

        for METHOD in $METHODS
        do
            echo "MODEL: $TEST_MODEL ROUND: $ROUND METHOD: $METHOD"
            python -u scaling_test.py "$METHOD" \
                2>&1 | tee "${RESULT_PREFIX}_${METHOD}.log"
        done
    done
done

python - <<'PY'
import json
import statistics
from pathlib import Path

summary = {}
for size in ["7B", "14B"]:
    native_times = []
    ours_times = []
    speedups = []
    token_agreement = []

    for rnd in [1, 2]:
        data = {
            method: json.loads(
                Path(f"scaling_results/{size}_round{rnd}_{method}.json").read_text()
            )
            for method in ["native", "ours"]
        }
        n, o = data["native"], data["ours"]

        assert n["mlp_hash"] == o["mlp_hash"]
        assert n["all_hash"] == o["all_hash"]
        assert n["graph_replay_verified"]
        assert o["graph_replay_verified"]

        native_times.extend(n["times"])
        ours_times.extend(o["times"])

        speedup = n["median_seconds"] / o["median_seconds"]
        speedups.append(speedup)
        agreement = 100 * sum(
            a == b for a, b in zip(n["tokens"], o["tokens"])
        ) / max(len(n["tokens"]), len(o["tokens"]))
        token_agreement.append(agreement)

        print(
            size, "ROUND", rnd,
            "native:", round(n["tokens_per_second"], 3),
            "ours:", round(o["tokens_per_second"], 3),
            "speedup:", round(speedup, 6),
            "agreement:", round(agreement, 4), "%",
            "stable:", n["stable"] and o["stable"]
        )

    native = statistics.median(native_times)
    ours = statistics.median(ours_times)
    speedup = native / ours
    summary[size] = {
        "native_tokens_per_second": 128/native,
        "ours_tokens_per_second": 128/ours,
        "speedup": speedup,
        "throughput_improvement_pct": 100*(speedup-1),
        "round_speedups": speedups,
        "token_agreement_pct": token_agreement,
        "weights_identical": True,
        "cuda_graph_verified": True
    }

Path("scaling_results/summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
