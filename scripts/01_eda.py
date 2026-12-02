"""Regenerate the EDA report for step 1."""
import sys

from fraud.run import main

if __name__ == "__main__":
    sys.exit(main(["eda", *sys.argv[1:]]))
