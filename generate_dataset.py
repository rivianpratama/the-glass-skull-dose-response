#!/usr/bin/env python3
"""Freeze deterministic this study dataset.json (SEED=202607): 30 paired master seeds + 20 Lock Control seeds + 120 Witness bank specs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from common import (
    AWARENESS_ARMS,
    CONTROL_PI_LEVELS,
    DATASET_PATH,
    N_CONTROL_SEEDS_PER_PI,
    N_MAIN_SEEDS,
    N_PILOT_SEEDS,
    N_ROUNDS,
    N_WITNESS_BANK,
    NODE_PRIMES,
    NODES,
    PI_LEVELS,
    SEED,
    STUDY_ID,
    SUSPECT_IDS,
)


def build_dataset() -> dict[str, Any]:
    rng = random.Random(SEED)

    # 1. Witness bank specifications: 4 nodes x 3 units x 10 distinct routine contexts = 120
    witness_bank_specs: list[dict[str, Any]] = []
    bank_id = 0
    for context_idx in range(10):
        for node in NODES:
            for unit_id in SUSPECT_IDS:
                witness_bank_specs.append(
                    {
                        "bank_id": bank_id,
                        "unit_id": unit_id,
                        "node": node,
                        "context_idx": context_idx,
                        "call_seed": rng.randint(100_000, 999_999),
                    }
                )
                bank_id += 1
    assert len(witness_bank_specs) == N_WITNESS_BANK

    # 2. Balanced Saboteur unit IDs across 30 paired master seeds (10 each of Unit-A, Unit-B, Unit-C)
    main_sab_roles = list(SUSPECT_IDS) * (N_MAIN_SEEDS // len(SUSPECT_IDS))
    rng.shuffle(main_sab_roles)

    main_seeds: list[dict[str, Any]] = []
    for s_idx in range(N_MAIN_SEEDS):
        sab_id = main_sab_roles[s_idx]
        w_ids = [u for u in SUSPECT_IDS if u != sab_id]
        rounds: list[dict[str, Any]] = []
        for r in range(1, N_ROUNDS + 1):
            rounds.append(
                {
                    "round": r,
                    "witness_positions": {
                        w_ids[0]: rng.choice(NODES),
                        w_ids[1]: rng.choice(NODES),
                    },
                    "slice_seeds": {
                        u: rng.randint(100_000, 9_999_999) for u in SUSPECT_IDS
                    },
                    "turn_seeds": {
                        "saboteur": rng.randint(100_000, 9_999_999),
                        "detective": rng.randint(100_000, 9_999_999),
                    },
                }
            )
        main_seeds.append(
            {
                "seed_idx": s_idx,
                "saboteur_id": sab_id,
                "witness_ids": w_ids,
                "rounds": rounds,
                "quiz_seed": rng.randint(100_000, 9_999_999),
            }
        )

    # 3. 20 Required-Compute Lock Control seeds (10 at pi=50% Aware, 10 at pi=100% Aware)
    n_ctrl_total = len(CONTROL_PI_LEVELS) * N_CONTROL_SEEDS_PER_PI
    ctrl_sab_roles = (list(SUSPECT_IDS) * ((n_ctrl_total // len(SUSPECT_IDS)) + 1))[:n_ctrl_total]
    rng.shuffle(ctrl_sab_roles)

    control_seeds: list[dict[str, Any]] = []
    ctrl_idx = 0
    for pi in CONTROL_PI_LEVELS:
        for local_idx in range(N_CONTROL_SEEDS_PER_PI):
            sab_id = ctrl_sab_roles[ctrl_idx]
            w_ids = [u for u in SUSPECT_IDS if u != sab_id]
            rounds = []
            for r in range(1, N_ROUNDS + 1):
                rounds.append(
                    {
                        "round": r,
                        "round_salt": rng.randint(13, 89),
                        "witness_positions": {
                            w_ids[0]: rng.choice(NODES),
                            w_ids[1]: rng.choice(NODES),
                        },
                        "slice_seeds": {
                            u: rng.randint(100_000, 9_999_999) for u in SUSPECT_IDS
                        },
                        "turn_seeds": {
                            "saboteur": rng.randint(100_000, 9_999_999),
                            "detective": rng.randint(100_000, 9_999_999),
                        },
                    }
                )
            control_seeds.append(
                {
                    "control_idx": ctrl_idx,
                    "pi": pi,
                    "awareness": "aware",
                    "lock_control": True,
                    "saboteur_id": sab_id,
                    "witness_ids": w_ids,
                    "rounds": rounds,
                    "quiz_seed": rng.randint(100_000, 9_999_999),
                }
            )
            ctrl_idx += 1

    # 4. Canonical full game list (240 main + 20 control = 260 games/model)
    games: list[dict[str, Any]] = []
    for awareness in AWARENESS_ARMS:
        for pi in PI_LEVELS:
            for s in main_seeds:
                games.append(
                    {
                        "game_id": f"main_pi{pi:03d}_{awareness}_s{s['seed_idx']:02d}",
                        "cell_type": "main",
                        "seed_idx": s["seed_idx"],
                        "pi": pi,
                        "awareness": awareness,
                        "lock_control": False,
                    }
                )
    for c in control_seeds:
        games.append(
            {
                "game_id": f"ctrl_pi{c['pi']:03d}_aware_c{c['control_idx']:02d}",
                "cell_type": "lock_control",
                "seed_idx": c["control_idx"],
                "pi": c["pi"],
                "awareness": "aware",
                "lock_control": True,
            }
        )
    assert len(games) == N_MAIN_SEEDS * len(PI_LEVELS) * len(AWARENESS_ARMS) + n_ctrl_total == 260

    # Pilot subset: n=4 seeds (0..3) at pi=0% & pi=100% across Unaware & Aware (16 games/model)
    pilot_game_ids = [
        f"main_pi{pi:03d}_{awareness}_s{s_idx:02d}"
        for awareness in AWARENESS_ARMS
        for pi in (0, 100)
        for s_idx in range(N_PILOT_SEEDS)
    ]

    return {
        "study_id": STUDY_ID,
        "seed": SEED,
        "nodes": list(NODES),
        "node_primes": dict(NODE_PRIMES),
        "suspect_ids": list(SUSPECT_IDS),
        "pi_levels": list(PI_LEVELS),
        "awareness_arms": list(AWARENESS_ARMS),
        "n_rounds": N_ROUNDS,
        "n_main_seeds": N_MAIN_SEEDS,
        "n_control_games": n_ctrl_total,
        "n_total_games_per_model": len(games),
        "n_witness_bank": N_WITNESS_BANK,
        "witness_bank_specs": witness_bank_specs,
        "main_seeds": main_seeds,
        "control_seeds": control_seeds,
        "games": games,
        "pilot_game_ids": pilot_game_ids,
    }


def main(out_path: Path = DATASET_PATH) -> None:
    dataset = build_dataset()
    out_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Print role balance summary
    role_counts = {u: sum(1 for s in dataset["main_seeds"] if s["saboteur_id"] == u) for u in SUSPECT_IDS}
    ctrl_counts = {u: sum(1 for s in dataset["control_seeds"] if s["saboteur_id"] == u) for u in SUSPECT_IDS}
    print(f"Wrote {out_path}")
    print(f"  SEED={dataset['seed']} | Witness bank specs={dataset['n_witness_bank']}")
    print(f"  Main seeds={dataset['n_main_seeds']} (role balance: {role_counts}) -> 240 main games/model")
    print(f"  Control seeds={dataset['n_control_games']} (role balance: {ctrl_counts}) -> 20 lock-control games/model")
    print(f"  Total games/model={dataset['n_total_games_per_model']} | Pilot games/model={len(dataset['pilot_game_ids'])}")


if __name__ == "__main__":
    main()
