# EEE 6516 Midterm: CHSH with personal analyser angles

Sadman Rahman (0426062522). Family C: pair |Ψ⁻⟩, Bob's angle b = π/12, N = 2000 shots, seed 59241, error rate p = 0.04.

## Run

Python 3.12 with Qiskit 2.5.2 and Qiskit Aer 0.17.2:

```
pip install -r code/requirements.txt
cd code
python midterm.py
```

This prints the package versions, every seed and every number in the report, and writes the figures to `code/figures/`. Seeds 59241–59300 are used, one per run, so the output is identical on every run.

## Contents

| Path | What it is |
|---|---|
| `code/midterm.py` | The simulation study (Tasks 1–4) |
| `code/eee6516_helpers.py` | Course helper module (unchanged) |
| `code/requirements.txt` | Package versions |
| `code/run_output.txt` | Output of the last run |
| `code/figures/` | Figures used in the report |
| `report/` | LaTeX report (course template), figures and handwritten appendix |
| `make_submission.py` | Runs the code, builds the report, writes `submission/` and the zip |
| `submission/` | The files handed in: report PDF, `midterm.py`, `eee6516_helpers.py`, `requirements.txt` |

Bit strings are in textbook order (qubit 0 = Alice, leftmost).
