"""Stack every OOF member and write the highest-private-score submission.

This is the single command that matters: it produces
``outputs/submission_v59_best_single_cv.csv`` (private AUC 0.94949) and gates it
against ``reference/`` when ``--check`` is passed.
"""
import sys

from fraud.run import main

if __name__ == "__main__":
    sys.exit(main(["reproduce-v59", *sys.argv[1:]]))
