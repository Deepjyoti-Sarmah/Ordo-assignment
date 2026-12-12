#!/usr/bin/env python3
"""Fit one metric scale from an identified endpoint pair and report held-out checks."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Endpoint:
    endpoint_id: str
    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class Pair:
    name: str
    start: Endpoint
    end: Endpoint
    tape_m: float


def distance(a: Endpoint, b: Endpoint) -> float:
    try:
        result = math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)
    except OverflowError as exc:
        raise ValueError("endpoint distance overflowed") from exc
    if not math.isfinite(result):
        raise ValueError("endpoint distance must be finite")
    return result


def measure(pair: Pair) -> float:
    model_distance = distance(pair.start, pair.end)
    if model_distance <= 0:
        raise ValueError(f"{pair.name}: endpoint positions must be distinct")
    if not math.isfinite(pair.tape_m) or pair.tape_m <= 0:
        raise ValueError(f"{pair.name}: tape length must be finite and positive")
    return model_distance


def parse_endpoint(value: str) -> Endpoint:
    fields = value.split(",")
    if len(fields) != 4 or not fields[0].strip():
        raise argparse.ArgumentTypeError("endpoint must be ID,X,Y,Z")
    try:
        coords = tuple(float(field) for field in fields[1:])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("endpoint coordinates must be numbers") from exc
    if not all(math.isfinite(coord) for coord in coords):
        raise argparse.ArgumentTypeError("endpoint coordinates must be finite")
    return Endpoint(fields[0].strip(), coords[0], coords[1], coords[2])


def parse_pair(value: str) -> Pair:
    fields = value.split(",")
    if len(fields) != 4:
        raise argparse.ArgumentTypeError("pair must be NAME,START_ID,END_ID,TAPE_METRES")
    try:
        tape_m = float(fields[3])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("tape length must be a number in metres") from exc
    if not math.isfinite(tape_m) or tape_m <= 0:
        raise argparse.ArgumentTypeError("tape length must be finite and positive")
    return Pair(fields[0], Endpoint(fields[1], 0, 0, 0), Endpoint(fields[2], 0, 0, 0), tape_m)


def build_pair(spec: Pair, endpoints: dict[str, Endpoint]) -> Pair:
    try:
        return Pair(spec.name, endpoints[spec.start.endpoint_id], endpoints[spec.end.endpoint_id], spec.tape_m)
    except KeyError as exc:
        raise ValueError(f"{spec.name}: unknown endpoint ID {exc.args[0]!r}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", action="append", type=parse_endpoint, required=True, metavar="ID,X,Y,Z", help="identified model-space position (model units)")
    scale_source = parser.add_mutually_exclusive_group(required=True)
    scale_source.add_argument("--fit", action="append", type=parse_pair, metavar="NAME,START_ID,END_ID,TAPE_METRES", help="single scale reference for an unscaled map; provide exactly once")
    scale_source.add_argument("--metric", action="store_true", help="map coordinates are already metres (e.g. VIO/ARCore poses); evaluate checks without fitting scale")
    parser.add_argument("--check", action="append", required=True, type=parse_pair, metavar="NAME,START_ID,END_ID,TAPE_METRES", help="held-out tape check; provide exactly three")
    parser.add_argument("--return", dest="return_pair", type=parse_pair, metavar="NAME,START_ID,END_ID,TAPE_METRES", help="optional independently verified same-location return")
    parser.add_argument("--return-state", choices=("unmeasured",), help="explicitly state drift was not measured")
    parser.add_argument("--return-reason", help="reason no independently verified return is available")
    parser.add_argument("--return-optimization", choices=("before", "after"), help="whether verified return distance is before or after loop optimization")
    args = parser.parse_args(argv)
    try:
        if len(args.check) != 3:
            raise ValueError("exactly three --check pairs are required")
        endpoints_list: list[Endpoint] = args.endpoint
        if any(not point.endpoint_id.strip() for point in endpoints_list):
            raise ValueError("endpoint IDs must be non-empty")
        endpoints = {point.endpoint_id: point for point in endpoints_list}
        if len(endpoints) != len(endpoints_list):
            raise ValueError("endpoint IDs must be unique")
        fit: Pair | None = None
        if not args.metric:
            if len(args.fit) != 1:
                raise ValueError("exactly one --fit reference is required")
            fit = build_pair(args.fit[0], endpoints)
        checks = [build_pair(pair, endpoints) for pair in args.check]
        names = [*([fit.name] if fit else []), *(pair.name for pair in checks)]
        if len(set(names)) != len(names):
            raise ValueError("fit and check names must be unique")
        used = {fit.start.endpoint_id, fit.end.endpoint_id} if fit else set[str]()
        for pair in checks:
            measure(pair)
            pair_ids = {pair.start.endpoint_id, pair.end.endpoint_id}
            if len(pair_ids) != 2 or pair_ids & used:
                raise ValueError(f"{pair.name}: endpoint references must be disjoint")
            used.update(pair_ids)
        if fit is None:
            scale_m_per_unit = 1.0
        else:
            fit_units = measure(fit)
            scale_m_per_unit = fit.tape_m / fit_units
            if not math.isfinite(scale_m_per_unit) or scale_m_per_unit <= 0:
                raise ValueError("fitted scale must be finite and positive")
        if not any(pair.tape_m > 5 for pair in checks):
            raise ValueError("at least one held-out tape check must exceed 5 m")
        if fit is None:
            print(f"Scale: {scale_m_per_unit:.9f} m/model-unit (metric map; no tape used for fit)")
        else:
            print(f"Scale: {scale_m_per_unit:.9f} m/model-unit (fit only: {fit.name})")
        for pair in checks:
            try:
                predicted_m = distance(pair.start, pair.end) * scale_m_per_unit
                signed_cm = (predicted_m - pair.tape_m) * 100
            except OverflowError as exc:
                raise ValueError(f"{pair.name}: check calculation overflowed") from exc
            if not math.isfinite(predicted_m) or not math.isfinite(signed_cm):
                raise ValueError(f"{pair.name}: check output must be finite")
            print(f"Check {pair.name}: signed_error_cm={signed_cm:+.3f} absolute_error_cm={abs(signed_cm):.3f} tape_m={pair.tape_m:.3f}")
        if args.return_pair:
            if not args.return_optimization:
                raise ValueError("--return requires --return-optimization before or after")
            ret = build_pair(args.return_pair, endpoints)
            if not math.isfinite(ret.tape_m) or ret.tape_m < 0:
                raise ValueError("verified return distance must be finite and non-negative")
            try:
                drift_m = distance(ret.start, ret.end) * scale_m_per_unit
            except OverflowError as exc:
                raise ValueError("verified return calculation overflowed") from exc
            if not math.isfinite(drift_m):
                raise ValueError("verified return output must be finite")
            print(f"Verified return drift ({args.return_optimization} loop optimization): {drift_m:.3f} m")
        else:
            if args.return_state != "unmeasured" or not args.return_reason:
                raise ValueError("provide --return NAME,... with verification stage, or --return-state unmeasured --return-reason")
            print(f"Drift: unmeasured ({args.return_reason})")
        return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
