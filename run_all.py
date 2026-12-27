"""Reproduce every result: python src/run_all.py (run from the project folder)."""
import q1
import q2
import q3
import q4
import q5
import q6


def main():
    """Run all questions, then build the report (Q5)."""
    for module in (q1, q2, q3, q4, q6, q5):
        print("Running", module.__name__)
        module.main()
    print("Done: see report/report.pdf")


if __name__ == "__main__":
    main()
