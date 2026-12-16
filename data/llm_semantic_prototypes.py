from __future__ import annotations

import itertools
import gc
import importlib.util
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from data.semantic_prototypes import (
    EPS,
    QUANTILES,
    _high,
    _low,
    _q,
    decode_json_field,
    extract_proto_stats,
    fit_thresholds,
    raw_sample_from_row,
)


METHOD_NAME = "scalematch_semantic_prototype_alignment"
ACTIVE_SEMANTIC_SCALES = ("macro", "meso")
VALID_QUANTILES = {f"q{int(round(q * 100)):02d}" for q in QUANTILES}

FEATURES_BY_SCALE = {
    "macro": [
        "macro_trx_count",
        "macro_active_days",
        "macro_amount_sum",
        "macro_amount_mean",
        "macro_amount_std",
        "macro_amount_max",
        "macro_event_entropy",
        "macro_geo_unique",
        "macro_geo_switches",
        "macro_geo_entropy",
        "macro_dialog_count",
        "macro_dialog_latest_gap",
        "abs_macro_amount_trend_recent_vs_old",
        "abs_macro_count_trend_recent_vs_old",
    ],
    "meso": [
        "meso_trx_count",
        "meso_active_days",
        "meso_amount_sum",
        "meso_amount_mean",
        "meso_amount_std",
        "meso_amount_max",
        "meso_amount_volatility",
        "meso_density_change",
        "meso_geo_switches",
        "meso_geo_active",
        "meso_geo_entropy",
        "meso_dialog_count",
        "meso_dialog_latest_gap",
        "meso_macro_count_ratio",
        "meso_macro_amount_ratio",
        "meso_macro_geo_switch_ratio",
        "event_type_js_meso_macro",
        "currency_js_meso_macro",
    ],
}

DEFAULT_TARGET_COUNTS = {"macro": 10, "meso": 8}


def _first_parameter_device(model: Any):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return getattr(model, "device", None)


def _manual_cuda_requested(model_cfg: Dict[str, Any]) -> bool:
    device_map = str(model_cfg.get("device_map", "") or "").strip().lower()
    if device_map in {"", "none", "null", "false", "manual", "manual_cuda", "cuda"}:
        return True
    if device_map == "auto" and importlib.util.find_spec("accelerate") is None:
        return bool(model_cfg.get("manual_cuda_if_no_accelerate", True))
    return False


def _manual_device(model_cfg: Dict[str, Any]):
    import torch

    requested = str(model_cfg.get("device", "cuda") or "cuda").strip().lower()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def _hf_load_kwargs(model_cfg: Dict[str, Any], dtype: Any, manual_cuda: bool) -> Dict[str, Any]:
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    if manual_cuda:
        return load_kwargs

    load_kwargs["device_map"] = str(model_cfg.get("device_map", "auto"))
    load_kwargs["low_cpu_mem_usage"] = True
    offload_folder = str(model_cfg.get("offload_folder", "") or "")
    if offload_folder:
        Path(offload_folder).mkdir(parents=True, exist_ok=True)
        load_kwargs["offload_folder"] = offload_folder
    return load_kwargs


@dataclass
class CandidateAccumulator:
    scale: str
    name: str
    rules: List[Dict[str, Any]]
    hits: int = 0
    label_sum: np.ndarray | None = None

    def update(self, matched: bool, label: np.ndarray) -> None:
        if not matched:
            return
        self.hits += 1
        if self.label_sum is None:
            self.label_sum = np.zeros_like(label, dtype=np.float64)
        self.label_sum += label.astype(np.float64)

    def summary(self, total_rows: int, base_rate: np.ndarray) -> Dict[str, Any]:
        label_sum = self.label_sum
        if label_sum is None:
            label_sum = np.zeros_like(base_rate, dtype=np.float64)
        coverage = float(self.hits / max(1, total_rows))
        label_rate = label_sum / max(1, self.hits)
        lift = label_rate / np.maximum(base_rate, EPS)
        max_lift = float(np.nanmax(lift)) if lift.size else 0.0
        mean_lift = float(np.nanmean(lift)) if lift.size else 0.0
        coverage_factor = min(1.0, coverage / 0.02) * min(1.0, 0.35 / max(coverage, EPS))
        score = float(max_lift * coverage_factor)
        return {
            "scale": self.scale,
            "name": self.name,
            "rules": self.rules,
            "coverage": coverage,
            "hits": int(self.hits),
            "label_rate": [float(x) for x in label_rate.tolist()],
            "label_lift": [float(x) for x in lift.tolist()],
            "max_lift": max_lift,
            "mean_lift": mean_lift,
            "score": score,
        }


def _rule_feature(rule: Dict[str, Any]) -> str:
    return str(rule.get("feature", "")).strip()


def _rule_op(rule: Dict[str, Any]) -> str:
    op = str(rule.get("op", "high")).strip().lower()
    return "low" if op == "low" else "high"


def _rule_quantile(rule: Dict[str, Any]) -> str:
    q = str(rule.get("quantile", "q80")).strip().lower()
    if q not in VALID_QUANTILES:
        return "q80"
    return q


def _rule_weight(rule: Dict[str, Any]) -> float:
    try:
        weight = float(rule.get("weight", 1.0))
    except Exception:
        weight = 1.0
    return max(0.05, min(5.0, weight))


def _rule_hard_match(stats: Dict[str, float], thresholds: Dict[str, Any], rule: Dict[str, Any]) -> bool:
    feature = _rule_feature(rule)
    op = _rule_op(rule)
    quantile = _rule_quantile(rule)
    value = float(stats.get(feature, 0.0))
    threshold = _q(thresholds, feature, quantile)
    if op == "low":
        return value <= threshold
    return value >= threshold


def _rule_soft_score(stats: Dict[str, float], thresholds: Dict[str, Any], rule: Dict[str, Any]) -> float:
    feature = _rule_feature(rule)
    op = _rule_op(rule)
    quantile = _rule_quantile(rule)
    if op == "low":
        return _low(stats, thresholds, feature, quantile)
    return _high(stats, thresholds, feature, quantile)


def _weighted_geomean(scores: List[Tuple[float, float]]) -> float:
    if not scores:
        return 0.0
    total_weight = sum(weight for _, weight in scores)
    if total_weight <= 0:
        return 0.0
    value = 0.0
    for score, weight in scores:
        value += weight * math.log(max(1e-4, min(1.0, float(score))))
    return float(math.exp(value / total_weight))


def apply_llm_prototypes(
    stats: Dict[str, float],
    thresholds: Dict[str, Any],
    specs: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for scale in ACTIVE_SEMANTIC_SCALES:
        scores = []
        for proto in specs.get("scales", {}).get(scale, []):
            weighted_scores: List[Tuple[float, float]] = []
            for rule in proto.get("positive_rules", []):
                weighted_scores.append((_rule_soft_score(stats, thresholds, rule), _rule_weight(rule)))
            for rule in proto.get("negative_rules", []):
                weighted_scores.append((1.0 - _rule_soft_score(stats, thresholds, rule), _rule_weight(rule)))
            scores.append(_weighted_geomean(weighted_scores))
        out[scale] = np.asarray(scores, dtype=np.float32)
    return out


def proto_counts_from_specs(specs: Dict[str, Any]) -> Dict[str, int]:
    return {
        "macro": len(specs.get("scales", {}).get("macro", [])),
        "meso": len(specs.get("scales", {}).get("meso", [])),
    }


def _iter_samples(cache_dir: str | Path, max_rows: int = 0) -> Iterable[Dict[str, Any]]:
    seen = 0
    for batch_file in sorted(Path(cache_dir).glob("batch_*.parquet")):
        df = pd.read_parquet(batch_file)
        for _, row in df.iterrows():
            yield raw_sample_from_row(row)
            seen += 1
            if max_rows > 0 and seen >= max_rows:
                return


def _label_from_sample(sample: Dict[str, Any], label_count: int) -> np.ndarray:
    label = decode_json_field(sample.get("label"), [])
    arr = np.asarray(label, dtype=np.float64).reshape(-1)
    if arr.size < label_count:
        arr = np.pad(arr, (0, label_count - arr.size), mode="constant")
    return arr[:label_count]


def _atomic_conditions(thresholds: Dict[str, Any]) -> List[CandidateAccumulator]:
    conditions: List[CandidateAccumulator] = []
    for scale, features in FEATURES_BY_SCALE.items():
        for feature in features:
            if feature not in thresholds.get("quantiles", {}):
                continue
            for op, quantile in [("high", "q80"), ("high", "q70"), ("low", "q20"), ("low", "q30")]:
                rule = {"feature": feature, "op": op, "quantile": quantile, "weight": 1.0}
                name = f"{scale}:{feature}:{op}:{quantile}"
                conditions.append(CandidateAccumulator(scale=scale, name=name, rules=[rule]))
    return conditions


def _candidate_matches(stats: Dict[str, float], thresholds: Dict[str, Any], rules: List[Dict[str, Any]]) -> bool:
    return all(_rule_hard_match(stats, thresholds, rule) for rule in rules)


def _select_top_atomic(
    summaries: List[Dict[str, Any]],
    top_k_per_scale: int,
) -> Dict[str, List[Dict[str, Any]]]:
    selected: Dict[str, List[Dict[str, Any]]] = {}
    for scale in ACTIVE_SEMANTIC_SCALES:
        items = [x for x in summaries if x.get("scale") == scale and x.get("hits", 0) > 0]
        items.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        selected[scale] = items[:top_k_per_scale]
    return selected


def discover_candidate_prototypes(
    cache_dir: str | Path,
    thresholds: Dict[str, Any],
    label_count: int,
    max_rows: int = 250000,
    atomic_top_k_for_pairs: int = 12,
    max_candidates_per_scale: int = 40,
) -> Dict[str, Any]:
    samples = list(_iter_samples(cache_dir, max_rows=max_rows))
    total_rows = len(samples)
    if total_rows == 0:
        raise FileNotFoundError(f"No samples available for prototype discovery: {cache_dir}")

    labels = [_label_from_sample(sample, label_count) for sample in samples]
    base_sum = np.sum(labels, axis=0)
    base_rate = base_sum / max(1, total_rows)

    atomic = _atomic_conditions(thresholds)
    stats_cache = [extract_proto_stats(sample) for sample in samples]
    for stats, label in zip(stats_cache, labels):
        for cand in atomic:
            cand.update(_candidate_matches(stats, thresholds, cand.rules), label)

    atomic_summaries = [cand.summary(total_rows, base_rate) for cand in atomic]
    selected_atomic = _select_top_atomic(atomic_summaries, atomic_top_k_for_pairs)

    pair_accumulators: List[CandidateAccumulator] = []
    for scale, items in selected_atomic.items():
        for left, right in itertools.combinations(items, 2):
            rules = list(left.get("rules", [])) + list(right.get("rules", []))
            features = {_rule_feature(rule) for rule in rules}
            if len(features) < 2:
                continue
            name = f"{scale}:pair:{left['name']}+{right['name']}"
            pair_accumulators.append(CandidateAccumulator(scale=scale, name=name, rules=rules))

    for stats, label in zip(stats_cache, labels):
        for cand in pair_accumulators:
            cand.update(_candidate_matches(stats, thresholds, cand.rules), label)

    pair_summaries = [cand.summary(total_rows, base_rate) for cand in pair_accumulators]
    all_summaries = atomic_summaries + pair_summaries

    candidates_by_scale: Dict[str, List[Dict[str, Any]]] = {}
    for scale in ACTIVE_SEMANTIC_SCALES:
        items = [
            x
            for x in all_summaries
            if x.get("scale") == scale and x.get("hits", 0) > 0 and 0.005 <= float(x.get("coverage", 0.0)) <= 0.60
        ]
        items.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        candidates_by_scale[scale] = items[:max_candidates_per_scale]

    return {
        "method": METHOD_NAME,
        "cache_dir": str(cache_dir),
        "sampled_rows": int(total_rows),
        "label_count": int(label_count),
        "base_label_rate": [float(x) for x in base_rate.tolist()],
        "features_by_scale": FEATURES_BY_SCALE,
        "candidates": candidates_by_scale,
    }


def _json_from_text(text: str) -> Any:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S | re.I)
    if fenced:
        cleaned = fenced.group(1).strip()

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0:
        candidates.append(cleaned[start : end + 1 if end > start else len(cleaned)])

    last_error: Exception | None = None
    for candidate in candidates:
        variants = [candidate, _repair_json_text(candidate)]
        for variant in variants:
            try:
                return json.loads(variant)
            except Exception as exc:
                last_error = exc
    raise ValueError(f"LLM output does not contain valid JSON: {last_error}")


def _repair_json_text(text: str) -> str:
    repaired = re.sub(r",\s*([}\]])", r"\1", text.strip())
    stack: List[str] = []
    in_string = False
    escape = False

    for ch in repaired:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
        elif ch == "]":
            if stack and stack[-1] == "[":
                stack.pop()

    if stack:
        repaired += "".join("}" if ch == "{" else "]" for ch in reversed(stack))
    return repaired


def _normalize_specs(raw_specs: Dict[str, Any], target_counts: Dict[str, int]) -> Dict[str, Any]:
    scales: Dict[str, List[Dict[str, Any]]] = {}
    raw_scales = raw_specs.get("scales", raw_specs)
    for scale in ACTIVE_SEMANTIC_SCALES:
        entries = raw_scales.get(scale, [])
        cleaned = []
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                continue
            positive_rules = []
            negative_rules = []
            for dst_name, src_rules in [("positive_rules", item.get("positive_rules", [])), ("negative_rules", item.get("negative_rules", []))]:
                target = positive_rules if dst_name == "positive_rules" else negative_rules
                for rule in src_rules:
                    if not isinstance(rule, dict):
                        continue
                    feature = _rule_feature(rule)
                    if feature not in FEATURES_BY_SCALE.get(scale, []):
                        continue
                    target.append(
                        {
                            "feature": feature,
                            "op": _rule_op(rule),
                            "quantile": _rule_quantile(rule),
                            "weight": _rule_weight(rule),
                        }
                    )
            if not positive_rules:
                continue
            name = str(item.get("name", f"{scale}_prototype_{idx}")).strip() or f"{scale}_prototype_{idx}"
            description = str(item.get("description", name)).strip() or name
            cleaned.append(
                {
                    "name": name,
                    "scale": scale,
                    "description": description,
                    "positive_rules": positive_rules,
                    "negative_rules": negative_rules,
                    "source": str(item.get("source", "qwen3_14b_data_summary")),
                }
            )
        scales[scale] = cleaned[: int(target_counts.get(scale, DEFAULT_TARGET_COUNTS[scale]))]
    return {
        "method": METHOD_NAME,
        "scales": scales,
    }


def _fallback_specs_from_candidates(candidates: Dict[str, Any], target_counts: Dict[str, int]) -> Dict[str, Any]:
    scales: Dict[str, List[Dict[str, Any]]] = {}
    for scale in ACTIVE_SEMANTIC_SCALES:
        entries = []
        for idx, cand in enumerate(candidates.get("candidates", {}).get(scale, [])[: int(target_counts.get(scale, DEFAULT_TARGET_COUNTS[scale]))]):
            rule_text = ", ".join(f"{r['feature']} {r['op']} {r['quantile']}" for r in cand.get("rules", []))
            entries.append(
                {
                    "name": f"{scale}_data_candidate_{idx}",
                    "scale": scale,
                    "description": f"Data-mined {scale} behavior pattern with rules: {rule_text}.",
                    "positive_rules": cand.get("rules", []),
                    "negative_rules": [],
                    "source": "data_candidate_fallback",
                }
            )
        scales[scale] = entries
    return {"method": METHOD_NAME, "scales": scales}


def _scale_cfg_int(value: Any, scale: str, default: int) -> int:
    if isinstance(value, dict):
        return int(value.get(scale, default))
    if value is None:
        return int(default)
    return int(value)


def _compact_candidate_for_prompt(candidate: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": candidate.get("name", ""),
        "rules": candidate.get("rules", []),
        "coverage": round(float(candidate.get("coverage", 0.0)), 6),
        "score": round(float(candidate.get("score", 0.0)), 6),
        "label_rate": [round(float(x), 6) for x in candidate.get("label_rate", [])],
        "label_lift": [round(float(x), 6) for x in candidate.get("label_lift", [])],
    }


def _scale_prompt_user(
    candidates: Dict[str, Any],
    llm_cfg: Dict[str, Any],
    scale: str,
    target_count: int,
    attempt: int = 0,
) -> Dict[str, Any]:
    top_k_default = {"macro": 12, "meso": 12}
    top_k = _scale_cfg_int(
        llm_cfg.get("top_candidates_per_scale", llm_cfg.get("llm_top_candidates_per_scale")),
        scale,
        top_k_default[scale],
    )
    scale_candidates = candidates.get("candidates", {}).get(scale, [])[:top_k]
    retry_note = []
    if attempt > 0:
        retry_note = [
            "The previous answer was invalid JSON. Return a complete JSON object with balanced braces.",
            "Keep descriptions concise and close every list/object.",
        ]
    return {
        "task": f"Generate {target_count} {scale} semantic prototypes from data-mined summaries.",
        "scale": scale,
        "target_count": target_count,
        "method_constraints": [
            "Use only the allowed_features for this scale.",
            "Rules must use op high/low and quantile names such as q70, q80, q20.",
            "Do not invent absolute numeric thresholds.",
            "Prefer candidates with reasonable coverage, lift, and distinct behavior semantics.",
            "Return exactly one JSON object. Do not use markdown.",
            "Use concise names and descriptions.",
            *retry_note,
        ],
        "base_label_rate": candidates.get("base_label_rate", []),
        "allowed_features": candidates.get("features_by_scale", FEATURES_BY_SCALE).get(scale, FEATURES_BY_SCALE[scale]),
        "candidates": [_compact_candidate_for_prompt(x) for x in scale_candidates],
        "output_schema": {
            "scales": {
                scale: [
                    {
                        "name": "snake_case_name",
                        "description": "short behavior meaning",
                        "positive_rules": [{"feature": "feature_name", "op": "high", "quantile": "q80", "weight": 1.0}],
                        "negative_rules": [],
                    }
                ]
            }
        },
    }


def _apply_chat_template(tokenizer: Any, messages: List[Dict[str, str]], enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generation_kwargs(tokenizer: Any, llm_cfg: Dict[str, Any], max_new_tokens: int) -> Dict[str, Any]:
    temperature = float(llm_cfg.get("temperature", 0.0))
    do_sample = temperature > 0.0
    kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
    }
    if tokenizer.eos_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.eos_token_id
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = float(llm_cfg.get("top_p", 0.8))
    return kwargs


def generate_specs_with_qwen(
    candidates: Dict[str, Any],
    cfg: Dict[str, Any],
    output_raw_path: str | Path | None = None,
) -> Dict[str, Any]:
    proto_cfg = cfg.get("model", {}).get("semantic_proto", {})
    llm_cfg = proto_cfg.get("llm_generator", {})
    target_counts = {
        "macro": int(proto_cfg.get("macro_count", DEFAULT_TARGET_COUNTS["macro"])),
        "meso": int(proto_cfg.get("meso_count", DEFAULT_TARGET_COUNTS["meso"])),
    }

    if not bool(llm_cfg.get("enabled", True)):
        return _fallback_specs_from_candidates(candidates, target_counts)

    model_path = str(llm_cfg.get("model_path", "") or "")
    if not model_path:
        raise ValueError("model.semantic_proto.llm_generator.model_path is required.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_name = str(llm_cfg.get("torch_dtype", "bfloat16")).lower()
    dtype = torch.bfloat16 if dtype_name in {"bf16", "bfloat16"} else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    manual_cuda = _manual_cuda_requested(llm_cfg)
    load_kwargs = _hf_load_kwargs(llm_cfg, dtype, manual_cuda)
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if manual_cuda:
        model = model.to(_manual_device(llm_cfg))
    model.eval()

    system = (
        "You are a senior financial behavior modeling researcher. "
        "Your task is to distill data-mined candidate behavior patterns into robust, computable prototype specs. "
        "Return JSON only. Do not use markdown."
    )
    model_device = _first_parameter_device(model)
    enable_thinking = bool(llm_cfg.get("enable_thinking", False))
    fallback_enabled = bool(llm_cfg.get("fallback_to_candidates", True))
    per_scale_generation = bool(llm_cfg.get("per_scale_generation", True))
    raw_payload: Dict[str, Any] = {
        "method": METHOD_NAME,
        "per_scale_generation": per_scale_generation,
        "raw_outputs": {},
        "errors": {},
    }

    def write_raw() -> None:
        if output_raw_path is not None:
            Path(output_raw_path).write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def generate_text(prompt: str, max_new_tokens: int) -> str:
        inputs = tokenizer([prompt], return_tensors="pt").to(model_device)
        with torch.no_grad():
            generated = model.generate(**inputs, **_generation_kwargs(tokenizer, llm_cfg, max_new_tokens))
        output_ids = generated[0][inputs.input_ids.shape[-1] :]
        return tokenizer.decode(output_ids, skip_special_tokens=True)

    try:
        if per_scale_generation:
            scales: Dict[str, List[Dict[str, Any]]] = {}
            fallback_specs = _fallback_specs_from_candidates(candidates, target_counts) if fallback_enabled else None
            retries = max(0, int(llm_cfg.get("json_retries", 1)))
            max_new_tokens_cfg = llm_cfg.get("max_new_tokens_per_scale", llm_cfg.get("max_new_tokens", 1536))

            for scale in ACTIVE_SEMANTIC_SCALES:
                target_count = int(target_counts[scale])
                scale_entries: List[Dict[str, Any]] = []
                max_new_tokens = _scale_cfg_int(max_new_tokens_cfg, scale, 1536)
                for attempt in range(retries + 1):
                    user = _scale_prompt_user(candidates, llm_cfg, scale, target_count, attempt=attempt)
                    messages = [
                        {"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                    ]
                    prompt = _apply_chat_template(tokenizer, messages, enable_thinking=enable_thinking)
                    text = generate_text(prompt, max_new_tokens=max_new_tokens)
                    raw_payload["raw_outputs"].setdefault(scale, []).append(text)
                    try:
                        raw_specs = _json_from_text(text)
                        normalized = _normalize_specs(raw_specs, {scale: target_count})
                        scale_entries = normalized["scales"].get(scale, [])[:target_count]
                        if not scale_entries:
                            raise ValueError(f"Qwen returned no valid {scale} prototypes.")
                        break
                    except Exception as exc:
                        raw_payload["errors"].setdefault(scale, []).append(str(exc))
                        write_raw()

                if not scale_entries:
                    if fallback_specs is None:
                        raise ValueError(f"LLM generated invalid prototype specs for scale={scale}.")
                    scale_entries = fallback_specs["scales"].get(scale, [])[:target_count]
                    raw_payload["errors"].setdefault(scale, []).append("fallback_to_candidates")
                scales[scale] = scale_entries
                raw_payload["counts"] = {name: len(items) for name, items in scales.items()}
                write_raw()

            return {"method": METHOD_NAME, "scales": scales}

        user = {
            "task": "Generate multi-scale semantic prototypes from data summaries.",
            "method_constraints": [
                "Use only the allowed features listed in features_by_scale.",
                "Rules must use op high/low and quantile names such as q70, q80, q20.",
                "Do not invent absolute numeric thresholds.",
                "Prefer prototypes with reasonable coverage, lift, and distinct behavior semantics.",
                "Macro means long-term profile and meso means recent transition.",
            ],
            "target_counts": target_counts,
            "base_label_rate": candidates.get("base_label_rate", []),
            "features_by_scale": candidates.get("features_by_scale", FEATURES_BY_SCALE),
            "candidates": candidates.get("candidates", {}),
            "output_schema": {
                "scales": {
                    "macro": [
                        {
                            "name": "snake_case_name",
                            "description": "behavior meaning",
                            "positive_rules": [{"feature": "feature_name", "op": "high", "quantile": "q80", "weight": 1.0}],
                            "negative_rules": [],
                        }
                    ],
                    "meso": [],
                }
            },
        }
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ]
        prompt = _apply_chat_template(tokenizer, messages, enable_thinking=enable_thinking)
        text = generate_text(prompt, max_new_tokens=int(llm_cfg.get("max_new_tokens", 4096)))
        raw_payload["raw_outputs"]["all"] = [text]
        write_raw()
        try:
            raw_specs = _json_from_text(text)
            normalized = _normalize_specs(raw_specs, target_counts)
        except Exception:
            if fallback_enabled:
                return _fallback_specs_from_candidates(candidates, target_counts)
            raise
        if any(len(normalized["scales"][scale]) == 0 for scale in ACTIVE_SEMANTIC_SCALES):
            if fallback_enabled:
                return _fallback_specs_from_candidates(candidates, target_counts)
            raise ValueError("LLM generated empty prototype specs for at least one scale.")
        return normalized
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def prototype_texts(specs: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for scale, entries in specs.get("scales", {}).items():
        texts = []
        for proto in entries:
            positive = "; ".join(
                f"{r['feature']} is {r['op']} {r['quantile']} weight {r.get('weight', 1.0)}"
                for r in proto.get("positive_rules", [])
            )
            negative = "; ".join(
                f"not {r['feature']} is {r['op']} {r['quantile']} weight {r.get('weight', 1.0)}"
                for r in proto.get("negative_rules", [])
            )
            texts.append(
                "Prototype scale: {scale}\nName: {name}\nDescription: {description}\nPositive evidence: {positive}\nNegative evidence: {negative}".format(
                    scale=scale,
                    name=proto.get("name", ""),
                    description=proto.get("description", ""),
                    positive=positive,
                    negative=negative or "none",
                )
            )
        out[scale] = texts
    return out


def encode_specs_with_embedding_model(
    specs: Dict[str, Any],
    cfg: Dict[str, Any],
    output_path: str | Path,
) -> Dict[str, Any]:
    proto_cfg = cfg.get("model", {}).get("semantic_proto", {})
    emb_cfg = proto_cfg.get("embedding_model", {})
    model_path = str(emb_cfg.get("model_path", "") or "")
    if not model_path:
        raise ValueError("model.semantic_proto.embedding_model.model_path is required.")

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    dtype_name = str(emb_cfg.get("torch_dtype", "bfloat16")).lower()
    dtype = torch.bfloat16 if dtype_name in {"bf16", "bfloat16"} else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    manual_cuda = _manual_cuda_requested(emb_cfg)
    load_kwargs = _hf_load_kwargs(emb_cfg, dtype, manual_cuda)
    model = AutoModel.from_pretrained(model_path, **load_kwargs)
    if manual_cuda:
        model = model.to(_manual_device(emb_cfg))
    model.eval()

    texts_by_scale = prototype_texts(specs)
    arrays: Dict[str, np.ndarray] = {}
    max_length = int(emb_cfg.get("max_length", 2048))
    batch_size = int(emb_cfg.get("batch_size", 16))
    with torch.no_grad():
        for scale, texts in texts_by_scale.items():
            chunks = []
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start : start + batch_size]
                inputs = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(_first_parameter_device(model))
                outputs = model(**inputs)
                hidden = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(dtype=hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                pooled = F.normalize(pooled.float(), dim=-1)
                chunks.append(pooled.cpu().numpy().astype(np.float32))
            arrays[scale] = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1), dtype=np.float32)

    output_path = Path(output_path)
    np.savez_compressed(output_path, **arrays)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "embedding_path": str(output_path),
        "embedding_dim": int(next((arr.shape[1] for arr in arrays.values() if arr.ndim == 2 and arr.shape[0] > 0), 0)),
        "proto_counts": {scale: int(arr.shape[0]) for scale, arr in arrays.items()},
    }


def fit_thresholds_from_cache(cache_dir: str | Path, max_rows: int = 0) -> Dict[str, Any]:
    def _iter() -> Iterable[Dict[str, float]]:
        for sample in _iter_samples(cache_dir, max_rows=max_rows):
            yield extract_proto_stats(sample)

    return fit_thresholds(_iter())
