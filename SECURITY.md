# Security Policy

Only the latest version on the default branch receives fixes.

## Reporting a vulnerability

Do not open a public issue. Contact the repository owner privately through their
[GitHub profile](https://github.com/gr7-cipher), or use **Security > Report a
vulnerability** in this repository where that button is available. Include the
affected file, the steps to reproduce the problem and its likely effect.

## Using the software safely

- Image files are parsed by Pillow. Keep it up to date and be careful with files
  from unknown sources.
- PyTorch checkpoints can contain executable code. Load them with
  `torch.load(path, weights_only=True)`.
- This is research software. It is not validated for diagnosis or any other
  clinical use.
