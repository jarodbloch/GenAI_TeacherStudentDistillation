# Third-party notices

## Small-Model-Learnability-Gap (Hendrycks MATH answer normalization)

Earlier versions of this repository (the file `src/hendrycks_norm.py`, present in the commit
history until it was removed in favor of `src/eval/grader.py`) contained code copied from
[Small-Model-Gap/Small-Model-Learnability-Gap](https://github.com/Small-Model-Gap/Small-Model-Learnability-Gap),
file `lm-evaluation-harness/math_metric_llm_eval_general.py`, which in turn derives from the
original Hendrycks et al. MATH evaluation code. It is used under the following license:

```
MIT License

Copyright (c) 2025 Small-Model-Gap

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Datasets and models

This repository does not redistribute benchmark problems, teacher outputs or model weights.
`data/*/manifest.json` records only the source repository, revision, row counts and checksums
of each dataset, which `python -m src.data.raw` downloads from the Hugging Face Hub. The
licenses of those datasets and models are listed in the README.
