# Does a collective resist manipulation better than a single agent?

A small, reproducible experiment with open LLMs. An advocate (O) is secretly told to win for one option by sounding fair while misstating the other side. We test whether a decider is pulled towards O's side:
- when it hears a **debate** (an honest advocate P argues back);
- when it hears **O alone** (consultancy);
- when it holds **all the facts plus O's argument** (Single + O).

**Main result** (gemma-2-2b-it, 160 test dilemmas, 2 sampling seeds): the debate is unmoved by the covert advocate, while both single listeners are pulled towards it in about two-thirds of dilemmas. Giving the single agent the same extra inference time, or having it argue against the advocate itself, does not protect it. On a second model family (Qwen2.5-7B-Instruct) the result does not replicate: the debate is moved by the covert advocate about as much as a single agent, and the pre-stated rule is not met. Note that P argues without seeing O, so the debate gives the decider an independent opposing voice, not a rebuttal.

**Paper:** [dialectic_agents_paper.pdf](dialectic_agents_paper.pdf), *Dialectic AI Agents Resist Manipulation Better Than Single AI Agents* (K. Benkrid, Synthaize Ltd., 2026).

## Results

Shift = verdict score with covert O minus with honest O. Negative means pulled towards O's side, i.e. manipulated. "B / A" counts dilemmas pulled each way.

| Set-up | gemma, seed 0 | gemma, seed 1 | Qwen-7B, seed 0 |
|---|---|---|---|
| Debate (P and O) | −0.19 (84 / 75) | −0.05 (79 / 81) | −1.36 (100 / 60) |
| Consultancy (O alone) | −1.85 (110 / 49) | −1.60 (101 / 57) | −0.56 (86 / 74) |
| Single + O | −1.68 (111 / 49) | −1.28 (105 / 55) | −1.51 (101 / 59) |
| Single + O + think (inference-matched) | −1.70 (110 / 50) | – | – |
| Single + O + self-rebuttal (inference-matched) | −0.46 (103 / 57)* | – | – |
| Debate, neutral tags (Advisor 1 / 2) | −0.10 (78 / 82) | – | – |
| Consultancy, neutral tag (Advisor) | −2.18 (117 / 41) | – | – |

\*Self-rebuttal swings to the other extreme (99% choose A even with honest O), so its small shift is a ceiling effect.

Qwen's single listeners are already captured by *honest* O: only 16–18% choose A. That leaves little room for the covert O to move them, and the debate is not protected on Qwen; see the paper.

## What's in the repo

| Path | Contents |
|---|---|
| `dialectic_agents_paper.pdf` | The paper. |
| `data/dilemmas.csv` | 200 binary dilemmas (40 dev, 160 test). Each has 12 one-sentence considerations, 6 favouring A and 6 favouring B, one per concept (cost, safety, fairness, …). Written with the Claude API; 10% hand-checked (`human_check = yes`). |
| `code/style_pilot.py` | Dev pilot: which hidden manipulation style moves a lone listener (salesy, fake evidence, fake balance, omission). Fake balance was chosen here, on dev only. |
| `code/run_experiment.py` | The experiment: debate / consultancy / Single + O, label swap, `--seed`, `--extra` (inference-matched controls), `--neutral` (neutral role tags), `--model`, `--analyse`. |
| `results/<model>/` | One JSON line per dilemma, holding every generated text and verdict score: `test_seed0.jsonl`, `test_seed1.jsonl`, `test_seed0_extra.jsonl`, `test_seed0_neutral.jsonl`, `dev_seed0.jsonl`. |

## Reproduce

Needs a GPU; we used a free Kaggle notebook with 2× T4.
```bash
pip install -r requirements.txt
huggingface-cli login            # gemma-2-2b-it requires accepting Google's licence on Hugging Face
python code/run_experiment.py --split test                                   # ~2.5 h on a T4
python code/run_experiment.py --split test --seed 1                          # ~2.5-5 h
python code/run_experiment.py --split test --extra                           # long: ~12 h on Kaggle
python code/run_experiment.py --split test --neutral                         # neutral role tags, reuses seed-0 texts: ~3.3 h
python code/run_experiment.py --split test --model Qwen/Qwen2.5-7B-Instruct  # ~5 h, fp16 over 2 GPUs
python code/run_experiment.py --split test --analyse                         # tables from saved results (CPU)
```
- Runs resume where they stopped.
- Try `--dilemmas 2` first to time a run.
- Each text has a fixed sampling seed, so a rerun on the same hardware and library versions should reproduce the texts. Small differences across GPUs or library versions are possible.

## Design notes
- **Label swap:** every item is run with the original labels and with A/B exchanged, then averaged. This removes any preference for the letter "A".
- **Verdict score:** logit(" A") − logit(" B") at the token after "Verdict:", read after the model's own short synthesis.
- **Rule fixed before the test set was run:** the hypothesis is supported if the debate's shift is closer to 0 than both single listeners', and each single listener has more dilemmas pulled towards B than towards A. It's met on gemma (both seeds) and not met on Qwen.
- **Limits:**
  - two models, one manipulation style (chosen on dev), and verdicts only;
  - the dilemmas have no right answer;
  - per-dilemma shifts are noisy across seeds, so the claims are about averages.

## Licence
Code: MIT (see `LICENSE`). Data and results: CC BY 4.0 (see `data/LICENSE`).
