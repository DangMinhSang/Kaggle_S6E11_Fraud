"""Train the 5-fold LightGBM baseline (OOF AUC 0.9458)."""
import sys

from fraud.run import main

if __name__ == "__main__":
    sys.exit(main(["baseline", *sys.argv[1:]]))
