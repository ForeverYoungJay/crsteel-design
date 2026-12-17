from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .data import DataQualityError, DataSchema, freeze_dataset, write_audit
from .screening import generate_candidates, run_external_calphad, screen_candidates
from .training import benchmark, evaluate_high_temperature, fit_final_model


def _csv_list(value: str | None) -> list[str] | None:
    return [item.strip() for item in value.split(",") if item.strip()] if value else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crsteel", description="9–12% Cr steel ML pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Audit raw long-format CSV without modifying it")
    audit.add_argument("--input")
    audit.add_argument("--output", default="outputs/audit")

    freeze = sub.add_parser("freeze", help="Create verified static, long and modelling tables")
    freeze.add_argument("--input")
    freeze.add_argument("--static-override")
    freeze.add_argument("--output", default="data/processed")

    bench = sub.add_parser("benchmark", help="Run repeated nested grouped validation")
    bench.add_argument("--table", default="data/processed/modeling_table.csv")
    bench.add_argument("--output", default="outputs/benchmark")
    bench.add_argument("--feature-sets", help="Comma-separated feature sets")
    bench.add_argument("--models", help="Comma-separated model names")
    bench.add_argument(
        "--split-mode",
        choices=["original_5fold", "grouped", "composition_ood"],
        help="Defaults to validation.split_mode in the YAML config",
    )

    fit = sub.add_parser("fit", help="Fit and save a calibrated final model bundle")
    fit.add_argument("--table", default="data/processed/modeling_table.csv")
    fit.add_argument("--output", default="outputs/final_model.joblib")
    fit.add_argument("--model")
    fit.add_argument("--feature-set")

    high = sub.add_parser("high-temperature", help="Evaluate a frozen model above its training boundary")
    high.add_argument("--table", default="data/processed/modeling_table.csv")
    high.add_argument("--bundle", default="outputs/final_model.joblib")
    high.add_argument("--output", default="outputs/high_temperature")

    generate = sub.add_parser("generate", help="Generate Sobol design candidates")
    generate.add_argument("--design-space", default="configs/design_space.example.yaml")
    generate.add_argument("--output", default="outputs/candidates_raw.csv")

    calphad = sub.add_parser("calphad", help="Run an external CALPHAD adapter")
    calphad.add_argument("--input", required=True)
    calphad.add_argument("--output", required=True)
    calphad.add_argument("--command", required=True, help="Use {input} and {output} placeholders")

    screen = sub.add_parser("screen", help="Filter and rank CALPHAD-enriched candidates")
    screen.add_argument("--bundle", default="outputs/final_model.joblib")
    screen.add_argument("--candidates", required=True)
    screen.add_argument("--output", default="outputs/candidates_ranked.csv")
    screen.add_argument("--design-space", default="configs/design_space.example.yaml")
    screen.add_argument("--temperature", type=float)
    screen.add_argument("--objective", choices=["lcb", "target"])
    screen.add_argument("--target-ys", type=float)
    screen.add_argument("--max-ood-ratio", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    schema = DataSchema.from_config(cfg["data"])
    try:
        if args.command == "audit":
            source = args.input or cfg["data"]["raw_csv"]
            result = write_audit(source, args.output, schema)
        elif args.command == "freeze":
            source = args.input or cfg["data"]["raw_csv"]
            result = freeze_dataset(source, args.output, schema, args.static_override)
        elif args.command == "benchmark":
            result = benchmark(
                args.table,
                args.output,
                cfg,
                _csv_list(args.feature_sets),
                _csv_list(args.models),
                args.split_mode,
            )
        elif args.command == "fit":
            bundle = fit_final_model(args.table, args.output, cfg, args.model, args.feature_set)
            result = {"model": bundle.model_name, "output": str(Path(args.output).resolve())}
        elif args.command == "high-temperature":
            result = evaluate_high_temperature(args.table, args.bundle, args.output)
        elif args.command == "generate":
            design_cfg = load_config(args.design_space)
            frame = generate_candidates(design_cfg, args.output)
            result = {"candidates": len(frame), "output": str(Path(args.output).resolve())}
        elif args.command == "calphad":
            run_external_calphad(args.input, args.output, args.command)
            result = {"output": str(Path(args.output).resolve())}
        elif args.command == "screen":
            design_cfg = load_config(args.design_space)
            screening_cfg = cfg.get("screening", {})
            frame = screen_candidates(
                args.bundle,
                args.candidates,
                args.output,
                args.temperature or float(screening_cfg.get("target_temperature_c", 600.0)),
                constraints=design_cfg.get("constraints", {}),
                objective=args.objective or screening_cfg.get("objective", "lcb"),
                target_ys_mpa=args.target_ys if args.target_ys is not None else screening_cfg.get("target_ys_mpa"),
                max_ood_ratio=args.max_ood_ratio or float(screening_cfg.get("max_ood_ratio", 1.5)),
            )
            result = {"ranked_candidates": len(frame), "output": str(Path(args.output).resolve())}
        else:
            raise AssertionError(args.command)
    except DataQualityError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
