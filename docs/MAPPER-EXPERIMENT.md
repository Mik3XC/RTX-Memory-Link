# Mapper experiment: next acceptance run

The preregistered [full lab design](FULL-LAB-DESIGN.md) defines the target-native oracle, dataset split, candidate-selection lock, statistical gates and stop rules. This shorter document gives the operational starting commands.

This is the working plan for the `mapper-research` branch. The frozen transport implementation and the original Redtail XMT4 source are outside this experiment. The current mapper is unaccepted: it used 512 training and 256 validation tokens, selected one source layer per target layer, and failed native-passed factual recall in two one-document audits.

## Input gates already run

- `tools/mapper_preflight.py recall` checked the four existing authored tasks with the same source-tokenizer setting as live capture: no special tokens, first 124 prompt tokens plus four generated tokens. All **4/4** expected facts are inside the captured prefix; source and target token IDs agreed on each document.
- The first `tools/mapper_preflight.py acceptance` check rejected the current held-out set: four distinct documents and 16 possible positions versus 96 documents / 384 positions. Review of upstream `gather_corpus()` found a further gate: it ignores text shorter than 2,000 characters. The preflight now mirrors that rule, so **0/4** current authored documents qualify for upstream acceptance. They remain useful smoke tests, not an independent acceptance corpus.
- The installed AitherKVCache transfer module's own self-test passed. Its acceptance code loads both checkpoints together, so the full run was not started on this 8 GB Mac after the sequential audit showed memory and swap pressure.

## Candidate preparation

Provide two separate collections: a diverse calibration corpus and an independent acceptance corpus. Each acceptance document must contain at least 2,000 characters and supply at least 160 source tokens; at least 96 distinct documents must survive exact-file hash, source/target token-ID and length checks. Keep the text and captured tensors in private storage. Do not choose mapper hyperparameters using the acceptance documents; maintain a separate validation split inside calibration. The upstream capture command chooses 64/24 **sequences**, not necessarily 64/24 distinct documents; inspect its document counts after capture.

On adequately provisioned hardware, capture more aligned training and validation rows than the current 512/256-token fit. Start with upstream sequential capture and full top-k fitting, then inspect K and V validation R² separately. Example candidate commands, after setting private paths and checking the installed CLI options:

```bash
python -m aither_kvcache.kvtransfer.capture \
  --source Qwen/Qwen3-0.6B --target Qwen/Qwen3-1.7B \
  --corpus /private/calibration --out /private/capture-candidate \
  --seq-len 128 --train-seqs 64 --val-seqs 24 \
  --batch-size 1 --device cuda --dtype float16

python -m aither_kvcache.kvtransfer.fit \
  --capture /private/capture-candidate --out /private/mapper-candidate --top-k 8
```

The fit's held-out tensor R² is a diagnostic, not an acceptance decision. Preserve the previous pack for comparison and never promote a new pack just because R² improves.

## Acceptance and task controls

```bash
python tools/mapper_preflight.py acceptance \
  --calibration-dir /private/calibration --eval-dir /private/acceptance \
  --seq-len 160 --cuts 32 64 96 128

python -m aither_kvcache.kvtransfer.transfer \
  --pack /private/mapper-candidate \
  --source Qwen/Qwen3-0.6B --target Qwen/Qwen3-1.7B \
  --corpus /private/acceptance --sequences 96 \
  --seq-len 160 --cuts 32 64 96 128 \
  --device cuda --dtype float16
```

Run the upstream evaluator **without `--record` first**. Its measured arms are target-native reference, translated cache, different-document control and no-context. The installed pack policy requires at least 384 positions, target top-1 agreement at least 0.80, and NLL delta no more than +0.25 nats/token. Check translated performance against the control, including by document, before recording a reviewed result into a copy of the candidate pack. The separate RTX audit must also show that translated KV consistently beats a time-scrambled cache and passes fact recall when the native target passes. A pack satisfying a numeric average while failing those controls stays unapproved.

For authored recall probes, run `tools/mapper_preflight.py recall` with the exact `--max-tokens` and `--source-generate` settings of the live audit. A missing fact in the captured prefix invalidates that task as evidence about mapping quality. Report warm native-cache reuse beside warm translated-cache reuse, and account for source inference, transport, translation and restoration before claiming any full-workflow speedup.

## Current execution boundary

This repository contains neither the private independent corpus nor an acceptance result. The 8 GB local Mac does not have demonstrated headroom for the upstream simultaneous-model evaluator. The next run requires a disjoint corpus and a machine sized for both model checkpoints and temporary KV arrays. Until then the acceptance status remains **pending**, and the existing fidelity failures remain the strongest evidence about this mapper.
