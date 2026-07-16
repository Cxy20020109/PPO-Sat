import ast
import csv
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TraceWorkloadStep:
    requests: np.ndarray
    tau_max: np.ndarray
    data_size: np.ndarray
    input_tokens: np.ndarray
    output_tokens: np.ndarray
    wireless_rate: Optional[float] = None
    server_workload: Optional[np.ndarray] = None


class TraceWorkloadProvider:
    """Replay normalized Alibaba trace workload for MD1JointEnv.

    Expected CSV formats:
    1. Vector per time slot:
       slot,requests,input_tokens,output_tokens,data_size,tau_max,wireless_rate,server_workload
       0,"[15, 20, ...]","[700, ...]",...

    2. One row per task type per time slot:
       slot,task_id,request_count,input_tokens,output_tokens,data_size,tau_max
       0,0,15,700,500,1.2,1.2

    Column aliases such as qps, prompt_length, response_length, data_size_mb,
    deadline, and timestep are accepted to make Alibaba trace preprocessing easier.
    """

    def __init__(
        self,
        csv_path,
        num_queue,
        num_server,
        base_tau_max,
        base_data_size,
        base_input_tokens,
        base_output_tokens,
        slot_seconds=600,
        request_scale=1.0,
        loop=True,
        random_start=True,
    ):
        self.csv_path = csv_path
        self.num_queue = int(num_queue)
        self.num_server = int(num_server)
        self.base_tau_max = np.asarray(base_tau_max, dtype=np.float32)
        self.base_data_size = np.asarray(base_data_size, dtype=np.float32)
        self.base_input_tokens = np.asarray(base_input_tokens, dtype=np.float32)
        self.base_output_tokens = np.asarray(base_output_tokens, dtype=np.float32)
        self.slot_seconds = float(slot_seconds)
        self.request_scale = float(request_scale)
        self.loop = bool(loop)
        self.random_start = bool(random_start)
        self.steps = self._load_csv()
        self.index = 0

        if not self.steps:
            raise ValueError(f"No workload rows were loaded from {csv_path}.")

        self.max_request_count = max(float(np.max(step.requests)) for step in self.steps)

    def reset(self, rng=None):
        if self.random_start and len(self.steps) > 1:
            if rng is None:
                self.index = int(np.random.randint(0, len(self.steps)))
            else:
                self.index = int(rng.integers(0, len(self.steps)))
        else:
            self.index = 0

    def next(self):
        if self.index >= len(self.steps):
            if not self.loop:
                self.index = len(self.steps) - 1
            else:
                self.index = 0

        step = self.steps[self.index]
        self.index += 1
        return step

    def _load_csv(self):
        with open(self.csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        if not rows:
            return []

        if self._has_vector_columns(rows[0]):
            return [self._row_to_vector_step(row) for row in rows]

        grouped = {}
        for row in rows:
            slot = self._read_slot(row)
            grouped.setdefault(slot, []).append(row)
        return [self._rows_to_slot_step(grouped[slot]) for slot in sorted(grouped)]

    def _has_vector_columns(self, row):
        return any(key in row and self._looks_like_vector(row.get(key)) for key in self._request_keys())

    def _row_to_vector_step(self, row):
        requests = self._read_vector_by_alias(row, self._request_keys(), self.base_requests())
        requests = self._requests_from_raw(requests)
        return TraceWorkloadStep(
            requests=requests,
            tau_max=self._read_vector_by_alias(row, ["tau_max", "deadline"], self.base_tau_max),
            data_size=self._read_vector_by_alias(
                row, ["data_size", "data_size_mb", "input_size_mb"], self.base_data_size
            ),
            input_tokens=self._read_vector_by_alias(
                row, ["input_tokens", "prompt_tokens", "prompt_length"], self.base_input_tokens
            ),
            output_tokens=self._read_vector_by_alias(
                row, ["output_tokens", "response_tokens", "response_length"], self.base_output_tokens
            ),
            wireless_rate=self._read_optional_float(row, ["wireless_rate", "wireless_rate_mbps"]),
            server_workload=self._read_optional_vector(row, ["server_workload", "server_load"], self.num_server),
        )

    def _rows_to_slot_step(self, rows):
        requests = np.zeros(self.num_queue, dtype=np.float32)
        tau_sum = np.zeros(self.num_queue, dtype=np.float32)
        data_sum = np.zeros(self.num_queue, dtype=np.float32)
        input_sum = np.zeros(self.num_queue, dtype=np.float32)
        output_sum = np.zeros(self.num_queue, dtype=np.float32)
        weight_sum = np.zeros(self.num_queue, dtype=np.float32)
        wireless_rates = []
        server_workload = None

        for row in rows:
            task_id = self._read_task_id(row)
            if task_id < 0 or task_id >= self.num_queue:
                continue

            req = self._read_request_count(row)
            requests[task_id] += req
            weight = max(req, 1.0)
            weight_sum[task_id] += weight
            tau_sum[task_id] += weight * self._read_first_float(row, ["tau_max", "deadline"], self.base_tau_max[task_id])
            data_sum[task_id] += weight * self._read_first_float(
                row, ["data_size", "data_size_mb", "input_size_mb"], self.base_data_size[task_id]
            )
            input_sum[task_id] += weight * self._read_first_float(
                row, ["input_tokens", "prompt_tokens", "prompt_length"], self.base_input_tokens[task_id]
            )
            output_sum[task_id] += weight * self._read_first_float(
                row, ["output_tokens", "response_tokens", "response_length"], self.base_output_tokens[task_id]
            )
            wireless = self._read_optional_float(row, ["wireless_rate", "wireless_rate_mbps"])
            if wireless is not None:
                wireless_rates.append(wireless)
            maybe_workload = self._read_optional_vector(row, ["server_workload", "server_load"], self.num_server)
            if maybe_workload is not None:
                server_workload = maybe_workload if server_workload is None else np.maximum(server_workload, maybe_workload)

        nonzero = weight_sum > 0
        tau_max = self.base_tau_max.copy()
        data_size = self.base_data_size.copy()
        input_tokens = self.base_input_tokens.copy()
        output_tokens = self.base_output_tokens.copy()
        tau_max[nonzero] = tau_sum[nonzero] / weight_sum[nonzero]
        data_size[nonzero] = data_sum[nonzero] / weight_sum[nonzero]
        input_tokens[nonzero] = input_sum[nonzero] / weight_sum[nonzero]
        output_tokens[nonzero] = output_sum[nonzero] / weight_sum[nonzero]

        return TraceWorkloadStep(
            requests=self._requests_from_raw(requests),
            tau_max=tau_max.astype(np.float32),
            data_size=data_size.astype(np.float32),
            input_tokens=np.round(input_tokens).astype(np.float32),
            output_tokens=np.round(output_tokens).astype(np.float32),
            wireless_rate=float(np.mean(wireless_rates)) if wireless_rates else None,
            server_workload=server_workload,
        )

    def _requests_from_raw(self, raw_requests):
        requests = np.asarray(raw_requests, dtype=np.float32) * self.request_scale
        return np.round(np.clip(requests, 0.0, None)).astype(np.float32)

    def base_requests(self):
        return np.zeros(self.num_queue, dtype=np.float32)

    def _read_slot(self, row):
        return int(self._read_first_float(row, ["slot", "time_slot", "timestep", "timestamp"], 0.0))

    def _read_task_id(self, row):
        return int(self._read_first_float(row, ["task_id", "queue_id", "task_type", "type"], 0.0))

    def _read_request_count(self, row):
        qps = self._read_optional_float(row, ["qps"])
        if qps is not None:
            return float(qps) * self.slot_seconds
        return self._read_first_float(row, self._request_keys(), 0.0)

    def _read_vector_by_alias(self, row, keys, default):
        for key in keys:
            if key in row and str(row.get(key, "")).strip() != "":
                vector = self._parse_vector(row[key], len(default))
                if vector is not None:
                    return vector.astype(np.float32)
        return np.asarray(default, dtype=np.float32).copy()

    def _read_optional_vector(self, row, keys, expected_len):
        for key in keys:
            if key in row and str(row.get(key, "")).strip() != "":
                vector = self._parse_vector(row[key], expected_len)
                if vector is not None:
                    return vector.astype(np.float32)
        return None

    def _read_optional_float(self, row, keys):
        for key in keys:
            if key in row and str(row.get(key, "")).strip() != "":
                try:
                    return float(row[key])
                except (TypeError, ValueError):
                    return None
        return None

    def _read_first_float(self, row, keys, default):
        value = self._read_optional_float(row, keys)
        return float(default) if value is None else float(value)

    def _parse_vector(self, raw, expected_len):
        try:
            values = np.asarray(ast.literal_eval(str(raw)), dtype=np.float32).reshape(-1)
        except (SyntaxError, ValueError, TypeError):
            try:
                values = np.asarray([float(x) for x in str(raw).split(";") if x.strip() != ""], dtype=np.float32)
            except ValueError:
                return None

        if values.size == 0:
            return None
        if values.size < expected_len:
            values = np.pad(values, (0, expected_len - values.size), mode="edge")
        return values[:expected_len]

    @staticmethod
    def _looks_like_vector(raw):
        text = str(raw or "").strip()
        return text.startswith("[") or ";" in text

    @staticmethod
    def _request_keys():
        return ["requests", "request_count", "count", "arrival", "lambda", "lambda_t"]
