"""Build the whole EEE 6516 midterm submission with one command.

    .venv\\Scripts\\python.exe make_submission.py

1. checks your hand formula in code/midterm.py against the exact values,
2. runs code/midterm.py (numbers -> code/run_output.txt, figures),
3. copies the figures into report/figures,
4. compiles the report (pdflatex, biber, pdflatex x2),
5. checks the 4-page limit and that no red "write yourself" box is left,
6. if everything passes, writes submission/ (the files to hand in) and
   0426062522-midterm.zip (the same files, zipped).

It never writes any report text for you; it only tells you what is left.
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
REPORT = os.path.join(ROOT, "report")
ID = "0426062522"
TEX = f"{ID}-midterm-report"
ZIP = os.path.join(ROOT, f"{ID}-midterm.zip")
SUBDIR = os.path.join(ROOT, "submission")   # same files as the zip, unzipped

todo = []


def step(msg):
    print(f"\n>>> {msg}")


def check_formula():
    step("checking predicted_E() against the exact Statevector values")
    sys.path.insert(0, CODE)
    import numpy as np
    import midterm as m
    if m.predicted_E(0.0, 0.0) is None:
        todo.append("Type your hand formula into predicted_E() in code/midterm.py")
        print("    predicted_E() is still empty")
        return
    worst = 0.0
    for k in range(7):
        b = k * np.pi / 8
        for a, bb in [(m.A0, b), (m.A0, -b), (m.A1, b), (m.A1, -b)]:
            worst = max(worst, abs(m.predicted_E(a, bb) - m.exact_E(a, bb)))
    for _, a, bb in m.SETTINGS:
        worst = max(worst, abs(m.predicted_E(a, bb) - m.exact_E(a, bb)))
    print(f"    largest |hand - exact| = {worst:.2e}")
    if worst > 1e-6:
        todo.append("predicted_E() does not match the exact values: "
                    "re-check your derivation (Task 1)")


def run_code():
    step("running code/midterm.py")
    out = subprocess.run([sys.executable, "midterm.py"], cwd=CODE,
                         capture_output=True, text=True, encoding="utf-8")
    with open(os.path.join(CODE, "run_output.txt"), "w", encoding="utf-8") as f:
        f.write(out.stdout + out.stderr)
    if out.returncode != 0:
        print(out.stdout[-2000:], out.stderr[-2000:])
        sys.exit("midterm.py failed; see code/run_output.txt")
    print("    ok, output saved to code/run_output.txt")
    os.makedirs(os.path.join(REPORT, "figures"), exist_ok=True)
    for f in glob.glob(os.path.join(CODE, "figures", "*.pdf")):
        shutil.copy2(f, os.path.join(REPORT, "figures"))
    print("    figures copied to report/figures")


def build_pdf():
    step("compiling the report")
    for cmd in (["pdflatex", "-interaction=nonstopmode", TEX + ".tex"],
                ["biber", TEX],
                ["pdflatex", "-interaction=nonstopmode", TEX + ".tex"],
                ["pdflatex", "-interaction=nonstopmode", TEX + ".tex"]):
        r = subprocess.run(cmd, cwd=REPORT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            sys.exit(f"{cmd[0]} failed; see report/{TEX}.log")
    with open(os.path.join(REPORT, TEX + ".aux"), encoding="utf-8",
              errors="replace") as f:
        aux = f.read()
    m = re.search(r"\\newlabel\{endofbody\}\{\{[^}]*\}\{(\d+)\}", aux)
    pages = int(m.group(1)) if m else -1
    print(f"    report body: {pages} pages (limit 4)")
    if pages > 4:
        todo.append(f"Report body is {pages} pages; cut it to 4 "
                    "(move the long derivation to report/appendix.pdf)")
    if os.path.exists(os.path.join(REPORT, "appendix.pdf")):
        print("    appendix.pdf attached after the references")


def check_tex():
    step("looking for red 'write yourself' boxes")
    with open(os.path.join(REPORT, TEX + ".tex"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    left = [i + 1 for i, line in enumerate(lines)
            if "\\studentwrites{" in line and "newcommand" not in line
            and not line.lstrip().startswith("%")]
    for n in left:
        todo.append(f"Replace the red box at report/{TEX}.tex line {n} "
                    "with your own text")
    print(f"    {len(left)} box(es) left")


def make_zip():
    """Write the submission files to submission/ and to the zip."""
    files = [(os.path.join(REPORT, TEX + ".pdf"), f"{TEX}.pdf")] + [
        (os.path.join(CODE, n), n)
        for n in ("midterm.py", "eee6516_helpers.py", "requirements.txt")]
    step("writing submission/ folder")
    if os.path.isdir(SUBDIR):
        shutil.rmtree(SUBDIR)
    os.makedirs(SUBDIR)
    for src, name in files:
        shutil.copy2(src, os.path.join(SUBDIR, name))
    print(f"    done: {SUBDIR}")
    step(f"writing {os.path.basename(ZIP)}")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for src, name in files:
            z.write(src, name)
    print(f"    done: {ZIP}")


if __name__ == "__main__":
    check_formula()
    run_code()
    build_pdf()
    check_tex()
    if todo:
        print("\n=== NOT READY. Still to do (yourself): ===")
        for i, t in enumerate(todo, 1):
            print(f"  {i}. {t}")
        print(f"\nThe draft PDF is at report/{TEX}.pdf. No zip was written.")
    else:
        make_zip()
        print("\n=== READY: upload the zip to Teams. ===")
