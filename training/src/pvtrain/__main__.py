import sys

from .cli import main

# The guard matters: dataloader workers started by `spawn` (Windows, macOS) import this module again.
if __name__ == "__main__":
    sys.exit(main())
