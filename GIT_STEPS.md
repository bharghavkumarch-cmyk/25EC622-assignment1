# Running and committing, step by step (Git Bash)

Type one command at a time. Comments after # need not be typed.

## 1. Unpack and enter the project
    cd ~
    unzip -o Downloads/25EC622_A1_final.zip
    cd 25EC622-assignment1
    source venv/Scripts/activate        # prompt shows (venv)

## 2. Install the libraries
    python -m pip install numpy pandas matplotlib scikit-learn reportlab pillow
    python -m pip freeze > requirements.txt

## 3. Remove the old file names (safe if they do not exist)
    rm -f src/q1_vectorization.py src/q1_plot.py src/q2_polyfit.py
    rm -f src/q3_bias_variance.py src/q4_eda.py src/q6_ridge.py src/make_report.py
    rm -f figures/q*.png

## 4. Check where you are
    git status          # new, changed and deleted files
    git log --oneline   # commits made so far

## 5. Run each question, look at the output, then commit

### Q1
    python src/q1.py
    git add -A src/common.py src/q1*.py requirements.txt .gitignore figures/Q1c_timing.png report/q1_results.txt
    git commit -m "Q1: vectorized distances and timing"

### Q2
    python src/q2.py
    git add -A src/q2*.py figures/Q2* report/q2.json
    git commit -m "Q2: underfitting and overfitting"

### Q3
    python src/q3.py
    git add -A src/q3*.py figures/Q3* report/q3.json
    git commit -m "Q3: bias-variance decomposition"

### Q4
    python src/q4.py
    git add -A src/q4*.py data figures/Q4* report/q4.json
    git commit -m "Q4: exploratory data analysis"

### Q6 (bonus; run before Q5 because the report uses it)
    python src/q6.py
    git add -A src/q6*.py figures/Q6* report/q6.json
    git commit -m "Q6: ridge regression"

### Q5 (report and README)
    python src/q5.py
    git add -A
    git commit -m "Q5: report, README and run script"

## 6. Verify
    git log --oneline    # your commits, newest first
    git status           # should say: working tree clean
    ls figures report
    explorer report

## 7. Make the submission zip
Close the report. In File Explorer open C:\Users\micro, copy the folder
25EC622-assignment1, delete `venv` from the COPY, then right-click it,
choose Send to > Compressed (zipped) folder, and name it
25EC622_A1_<RollNo>.zip. Turn on View > Hidden items and check .git is there.

## Common messages
- "command not found" for pip: use `python -m pip`.
- "No module named ...": activate venv, then repeat step 2.
- "nothing to commit": those files are already committed; continue.
- "LF will be replaced by CRLF": harmless.
- Stuck at a `>` prompt: press Ctrl + C.
