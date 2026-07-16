import argparse
import csv
from collections import defaultdict
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert Alibaba GenAI request trace rows to MD1JointEnv workload CSV."
    )
    parser.add_argument("--input", required=True, help="Path to Alibaba request trace CSV.")
    parser.add_argument("--output", required=True, help="Output normalized workload CSV.")
    parser.add_argument("--num-queue", type=int, default=8)
    parser.add_argument("--slot-seconds", type=float, default=600.0)
    parser.add_argument("--time-col", default="timestamp")
    parser.add_argument("--task-col", default="")
    parser.add_argument("--prompt-col", default="prompt_length")
    parser.add_argument("--output-col", default="")
    parser.add_argument("--latency-col", default="")
    parser.add_argument("--data-size-col", default="")
    parser.add_argument("--default-output-tokens", type=float, default=500.0)
    parser.add_argument("--default-data-size", type=float, default=1.0)
    parser.add_argument("--default-tau-max", type=float, default=1.2)
    return parser.parse_args()


def read_float(row, key, default):
    if not key:
        return float(default)
    value = row.get(key, "")
    if value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def read_time_value(row, key, default):
    value = row.get(key, "") if key else ""
    if value == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).timestamp()
        except ValueError:
            continue
    return float(default)


def task_to_queue(row, task_col, num_queue):
    if not task_col:
        return 0
    raw = row.get(task_col, "")
    try:
        return int(float(raw)) % num_queue
    except (TypeError, ValueError):
        return stable_bucket(raw, num_queue)


def stable_bucket(text, num_queue):
    value = 0
    for ch in str(text):
        value = (value * 131 + ord(ch)) % 1000003
    return value % num_queue


def main():
    args = parse_args()
    buckets = defaultdict(lambda: defaultdict(list))

    with open(args.input, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_id, row in enumerate(reader):
            timestamp = read_time_value(row, args.time_col, row_id)
            slot = int(timestamp // args.slot_seconds)
            task_id = task_to_queue(row, args.task_col, args.num_queue)
            buckets[slot][task_id].append(
                {
                    "input_tokens": read_float(row, args.prompt_col, 700.0),
                    "output_tokens": read_float(
                        row, args.output_col, args.default_output_tokens
                    ),
                    "data_size": read_float(
                        row, args.data_size_col, args.default_data_size
                    ),
                    "tau_max": read_float(row, args.latency_col, args.default_tau_max),
                }
            )

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "slot",
            "task_id",
            "request_count",
            "input_tokens",
            "output_tokens",
            "data_size",
            "tau_max",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for slot in sorted(buckets):
            for task_id in range(args.num_queue):
                rows = buckets[slot].get(task_id, [])
                if not rows:
                    continue
                writer.writerow(
                    {
                        "slot": slot,
                        "task_id": task_id,
                        "request_count": len(rows),
                        "input_tokens": mean(row["input_tokens"] for row in rows),
                        "output_tokens": mean(row["output_tokens"] for row in rows),
                        "data_size": mean(row["data_size"] for row in rows),
                        "tau_max": mean(row["tau_max"] for row in rows),
                    }
                )


def mean(values):
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


if __name__ == "__main__":
    main()
