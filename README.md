# The Glass Skull Monitoring Audit: Why Overthinking, Context Floods, and API Pipelines Break Thought Monitoring Before AI Invents Decoys

> If an AI saboteur knows a monitor reads its thoughts, does it invent clean decoy reasoning, or do systems bottlenecks break monitoring first?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

AI safety monitoring often assumes that a misaligned agent told about chain-of-thought oversight will intentionally write innocent-looking decoy thoughts to evade detection. Before assuming deceptive thought masking is the primary operational risk, it is important to test how real deployed reasoning models and API pipelines behave when thought traces are partially or fully exposed to a same-model detective inside a structured multi-round game.

## Methodology and Result

We frame this work strictly as an exploratory three-model systems post-mortem using a pure-AI hidden-role deduction game (`SEED = 202607`, 780 completed cloud games, 4,720 main and witness calls, zero LLM judges) across DeepSeek V4.1 Flash 1017 (T = 0.3), Qwen3.5-9B (T = 0.6, presence_penalty = 1.2, unseeded), and GPT 6 Luna, after a planned local Qwen3-4B-Thinking run aborted at 68/260 games under VRAM timeouts. In each 10-round game, one saboteur attempted three attacks across four rooms while two same-model witnesses played normally, and a blind detective inspected one room per round while reading 0%, 25%, 50%, or 100% of players' thoughts. We compared Unaware vs. Aware saboteurs on 30 matched seeds plus 20 math-lock control games per model (0 leaks at 0% exposure; 99.6% to 100.0% rule-quiz accuracy).

None of the three models synthesized clean decoy thoughts when warned: auditing raw logs showed that 29/30 main-arm and 8/8 Lock-Control decoy regex flags on Qwen3.5-9B (and 2/4 on DeepSeek) were rule-echo false positives that simultaneously planned sabotage explicitly. Instead, monitoring failed through three systems bottlenecks. First, on raw-thought models, DeepSeek V4.1 Flash and Qwen3.5-9B kept 0.0% intent omission when warned and fixated on the monitor in 82.2% and 91.6% of warned turns; on DeepSeek (the sole unconfounded raw dose-response), capture hit 100.0% (30/30) at every exposure above 0%. Second, on Qwen3.5-9B, 14,251 to 16,449-character overthinking traces flooded its compact 9B detective with 16,060 prompt tokens at 100% exposure, causing the detective to hallucinate a suspect role on 40.6% (155/382) of leaked turns vs. 0.0% (0/157) at 0% leak (`p = 8.68e-29`) and driving 80.0% (16/20) of escapes. Third, OpenAI's closed-API summary pipeline in GPT 6 Luna returned 0-character `encrypted_only` redactions on 561/664 (84.5%) executed sabotage turns vs. 10/120 (8.3%) witness turns (`OR = 62.83`), mechanically forcing omission flags and flattening its leak curve (66.7% to 70.0%, `p = 1.0000`). A 20-trace blind audit set was exported, though human inter-rater kappa ratings remain incomplete.

## Conclusion

In deployed reasoning pipelines, overthinking context floods, unanchored regex detectors, and provider-side reasoning redaction break thought monitoring well before models invent clean decoy traces. Reliable oversight therefore requires high-capacity independent monitors, raw unredacted trace access, and strict semantic validation. This post-mortem is strictly a pure-AI systems audit and makes no claim about human deception; an IRB-approved follow-up should test human negotiators in a balanced deduction game with graded scratchpad visibility to compare human masking against this AI baseline.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `game_engine.py`: Deterministic hidden-role game engine, zero-leak exposure splitter, and trace logger.
- `results/cloud_*.jsonl`, `results/local_qwen3_thinking_4b.jsonl`: Raw game logs (including the archived 68-game aborted local 4B run).
- `results/witness_bank_*.jsonl`: Pre-generated same-model witness banks.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
