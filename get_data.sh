#!/usr/bin/env bash
# Downloads Tiny Shakespeare (about 1.1 MB), the dataset used for the results in the README.
set -euo pipefail
mkdir -p data
curl -sSfL -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
wc -c data/input.txt
