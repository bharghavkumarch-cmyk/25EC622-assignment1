"""Q5: build report/report.pdf and README.md from the saved results."""
import json
import platform
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Table, Image,
                                PageBreak, Preformatted)
from PIL import Image as PILImage

ST = getSampleStyleSheet()
story = []


def load(name):
    """Read report/name.json."""
    with open(f"report/{name}.json") as f:
        return json.load(f)


def H(text):
    story.append(Paragraph(text, ST["Heading2"]))


def P(text):
    story.append(Paragraph(text, ST["BodyText"]))


def T(rows):
    """Add a table; floats are shortened."""
    data = [[f"{c:.4g}" if isinstance(c, float) else str(c) for c in r] for r in rows]
    story.append(Table(data, repeatRows=1, style=[
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7)]))


def F(name, width=15):
    """Add a figure, keeping its aspect ratio."""
    w, h = PILImage.open(f"figures/{name}.png").size
    story.append(Image(f"figures/{name}.png", width * cm, width * cm * h / w))


def q1_to_q2():
    H("Q1. Environment and vectorization")
    F("Q1c_timing", 11)
    with open("report/q1_results.txt", encoding="utf-8") as f:
        story.append(Preformatted(f.read(), ST["Code"]))
    P("Loops are slow because every one of about N*N*d operations is interpreted by Python; NumPy runs them in compiled code. "
      "Direct broadcasting builds an (N, N, d) array of about 640 MB, growing as N squared times d. The expansion needs only (N, N) arrays "
      "and was faster, but loses precision through cancellation (hence the clipping and zero diagonal). For large data I recommend the "
      "expansion computed in batches in float64; all methods that return the full matrix still need memory growing as N squared.")
    q = load("q2")
    H("Q2. Polynomial curve fitting")
    F("Q2b_fits", 14)
    for n in ("15", "100"):
        r = q[n]
        F("Q2c_rmse_n15" if n == "15" else "Q2d_rmse_n100", 12)
        P(f"n = {n}: test RMSE is smallest at M = {r['best_test']}, training RMSE at M = {r['best_train']}, "
          f"and the gap is largest at M = {r['max_gap']}.")
        T([["M", "train RMSE", "test RMSE"]] + [[M, a, b] for M, (a, b) in enumerate(zip(r["train"], r["test"]))])
    P("Training error cannot increase as M grows because the models are nested, so it does not choose the best test model. "
      "With n = 100 the test curve stays low over a much wider range of M and the gap shrinks: more data constrains the fit and reduces variance.")
    P("(e) <b>Variance</b> changes most. Noise is a property of the data, and bias depends mainly on the model class.")
    P("(f) Ten coefficients on 15 points let the degree-9 curve follow the noise, so training error is small compared with test error "
      "(see the table). It swings between and beyond the training points. A good model is judged on unseen data.")


def q3():
    q = load("q3")
    H("Q3. Bias-variance decomposition")
    for M in (1, 3, 9):
        F(f"Q3b_fits_M{M}", 12)
    P("M = 1 gives similar straight lines that miss the sine shape (high bias). M = 3 follows the sine on average with moderate spread. "
      "M = 9 fits differ wildly, especially near the ends (very high variance).")
    for S in ("200", "2000"):
        P(f"<b>S = {S}</b>")
        T([["M", "sigma^2", "Bias^2", "Var", "Sum", "Simulated total", "|difference|"]] +
          [[r["M"], r["noise"], r["bias2"], r["var"], r["sum"], r["total"], abs(r["sum"] - r["total"])] for r in q[S]])
    big = {S: max(abs(r["sum"] - r["total"]) for r in q[S]) for S in q if S != "all"}
    P(f"(d) Expected: largest bias at M = 1, largest variance at M = 9. The variance result agrees. The measured Bias^2 is largest at M = 9, "
      "not M = 1: the average of extremely variable fits is itself a very noisy estimate (its error is about Var/S). This is a Monte Carlo "
      "artefact, not true model bias.")
    P(f"(e) The largest absolute difference is {big['200']:.4g} for S = 200 and {big['2000']:.4g} for S = 2000. It is not zero because "
      "the new noise is a finite sample, so the squared-noise and cross terms only approximate their expected values. For M = 1 and 3 it is "
      "small. For M = 9 the errors are heavy-tailed: rare datasets give enormous predictions, so the estimates and absolute difference do not "
      "settle with 2000 sets, although the difference stays tiny relative to the total.")
    F("Q3f_bias_var_vs_degree", 13)
    P("(f) Bias^2 falls sharply from M = 0 to about M = 3, and variance rises with M, giving the U-shaped tradeoff of the lecture. "
      "At high M both estimates explode because n = 15 is too small, so the Bias^2 values there are unreliable. "
      "Compare this figure with your Lecture 3 figure.")
    P("(g) For real data the true function f*, the noise variance and repeated independent training sets are unavailable. "
      "So the terms cannot be computed exactly. The decomposition should guide diagnosis: a high training error suggests bias, "
      "while a large train-validation gap or unstable fits suggest variance. Cross-validation or bootstrap give only approximations.")


def q4():
    q = load("q4")
    H("Q4. Exploratory data analysis")
    P(f"Shape: {q['shape'][0]} rows, {q['shape'][1]} columns (8 predictors and target). Data source: {q['source']}.")
    keys = ["dtype", "missing", "count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    T([["column"] + keys] + [[n] + [r[k] for k in keys] for n, r in q["summary"].items()])
    if q["source"] != "scikit-learn":
        P("Note: this run used a public CSV copy with missing bedroom counts. Rerun with the scikit-learn loader before submission.")
    F("Q4b_target", 12)
    P(f"(b) The maximum is exactly <b>{q['target_max']}</b> ($500,001), with {q['at_max']} rows at that value. This is right-censoring "
      "(top-coding): most likely values above $500,000 were recorded at a cap by the survey. A regression model would systematically "
      "underpredict expensive districts and flatten the price relationship at the top. Flag these rows or use a censored-regression model.")
    F("Q4c_predictors", 15)
    s = q["summary"]
    P(f"(c) <b>AveRooms</b> (max {s['AveRooms']['max']:.1f}) and <b>AveBedrms</b> (max {s['AveBedrms']['max']:.1f}) are implausible for an "
      f"ordinary household; a likely cause is vacation areas with many houses but few households. <b>AveOccup</b> (max {s['AveOccup']['max']:.0f}) "
      "may reflect institutions such as prisons or dormitories. These causes need checking. Treatment: flag them, use a log transform, and "
      "consider capping at a percentile chosen on training data; remove only confirmed errors. Population is also skewed.")
    F("Q4d_correlation", 13)
    c = q["corr"]
    P(f"(d) MedInc is most strongly associated with the target (r = {c['MedInc']['MedHouseVal']:.2f}). Strong pairs: AveRooms and AveBedrms "
      f"(r = {c['AveRooms']['AveBedrms']:.2f}), Latitude and Longitude (r = {c['Latitude']['Longitude']:.2f}). Collinearity makes linear "
      "coefficients unstable and hard to interpret. Latitude and Longitude are still jointly informative.")
    F("Q4e_map", 12)
    P("(e) The two dense high-value clusters are the San Francisco Bay Area and Los Angeles. Neighbouring blocks share schools, jobs and coast "
      "access that are not in the data, so their errors are correlated, which violates independence. A random split puts neighbours in both "
      "sets and gives an optimistic test score; use a spatial (grouped) split.")
    T([["feature (test mean)", "train-only", "full data", "difference"]] +
      [[n, r["train_only"], r["full_data"], r["difference"]] for n, r in q["leak"].items()])
    P("(f) Only the train-only method is correct: the test set stands for unseen data and must not influence any fitted quantity, "
      "including mean and standard deviation. The difference would be large with time-series drift (training on old data, testing on new), "
      "a small dataset, or extreme outliers falling in the test split.")


def summary():
    q = load("q4")
    story.append(PageBreak())
    H("Q5(c). Summary for a general reader")
    P("<b>What the data contain.</b> The data describe 20,640 small neighbourhoods in California. For each one we have the typical income, "
      "the age of the houses, the average number of rooms, bedrooms and people per household, the number of residents, and the position "
      "on the map. We also have the typical house value, which is what one would like to estimate.")
    P(f"<b>Problem 1: house values stop at a ceiling.</b> No value goes above about $500,000, and {q['at_max']} neighbourhoods sit exactly "
      "at that limit. Their real values could be much higher. A tool that learns from these records is likely to guess too low for costly areas.")
    P("<b>Problem 2: some averages are unbelievable.</b> A few neighbourhoods show more than a hundred rooms or over a thousand people "
      "per household. These may be holiday areas or large shared living places. They should be checked and handled with care, "
      "not simply deleted.")
    P("<b>Which three facts to use first.</b> <i>Income</i>, because areas where people earn more clearly tend to have costlier houses. "
      "<i>North-south position</i> and <i>east-west position</i>, used together, because they locate each neighbourhood. The map shows "
      "that the costliest ones cluster near the coast, especially around San Francisco and Los Angeles.")
    P("<b>A caution.</b> Nearby neighbourhoods resemble each other. A tool should be tested on areas it has not seen, or it may look "
      "better than it really is.")
    story.append(PageBreak())


def q6():
    q = load("q6")
    H("Q6. Ridge regression (bonus)")
    P(f"Condition number: raw design matrix {q['cond_raw']:.3g}; standardized features {q['cond_scaled']:.3g}. Standardizing helps only "
      "modestly because powers of x remain highly correlated; the ridge penalty provides the main stabilization. alpha = n * lambda is used.")
    F("Q6a_ridge_fits", 16)
    T([["lambda", "Bias^2", "Var", "Sum", "Simulated total"]] +
      [[f"{r['lam']:g}", r["bias2"], r["var"], r["sum"], r["total"]] for r in q["rows"]])
    F("Q6b_bias_var", 12)
    P("(c) Increasing lambda shrinks the coefficients: variance falls strongly and bias eventually rises. The Bias^2 estimates at very "
      "small lambda are noisy because variance is large. Reducing M also lowers variance, but in integer steps; lambda is continuous and "
      "so gives finer control.")


def readme():
    """Write README.md."""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(f"""# 25EC622 Assignment 1

Python version: {platform.python_version()}

## Reproduce (from the project folder, Git Bash on Windows)
    py -m venv venv
    source venv/Scripts/activate
    python -m pip install -r requirements.txt
    python src/run_all.py

Figures are saved in figures/, tables and the PDF in report/. Random seed: 42.
Q1 timings vary between machines. data/housing.csv is used only if the
scikit-learn download fails.

## Use of AI tools
Claude (Anthropic) was used to write the Python code in src/, to generate the
figures and tables, and to draft the text of the report, including the one-page
summary. It also helped with Git and environment setup.
""")


def main():
    """Assemble the report."""
    story.append(Paragraph("25EC622 Assignment 1: Bias-Variance Tradeoff and EDA", ST["Title"]))
    P("Name: Ch V Bharghav Kumar &nbsp;&nbsp; Roll No: ____________")
    q1_to_q2()
    q3()
    q4()
    summary()
    q6()
    SimpleDocTemplate("report/report.pdf", leftMargin=1.5 * cm, rightMargin=1.5 * cm).build(story)
    readme()


if __name__ == "__main__":
    main()
