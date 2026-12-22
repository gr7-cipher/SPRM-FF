# Contributing

Bug reports, questions and pull requests are welcome.

## Reporting a problem

Open an issue with the command you ran, the full error message, your Python and
package versions, and the shape and bit depth of your images. Do not attach
unpublished recordings; a small synthetic example is better.

## Changing the code

1. Install the development tools: `pip install -e ".[video,learning,dev]"`.
2. Make the change on a branch, with a test that fails without it.
3. Run `pytest` and `ruff check .`.
4. Open a pull request that says what changed and why.

The detector's default settings reproduce the event counts in the paper. If a change
alters the detections at default settings, say so in the pull request and give
the counts before and after.

## Results

Report only numbers that code in this repository produced. State the data, the
split, the seed and the command, and label results on synthetic data as such.

By contributing you agree that your work is released under the MIT License.
