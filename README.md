# Arbor-Check

A small Python experiment that checks a claim from the paper "Discovering Circuits by Factorizing Weight-Activation Products" (Bertram and Dyballa, arXiv 2612.13196): for non-negative inputs, factorising the positive weight-times-input products gives the same image scores as factorising the inputs scaled by the size of their outgoing positive weights.

## Releases

- [Download Arbor-Check.exe (v1.0.0)](https://github.com/polarvapourer/Arbor-Check/releases/download/v1.0.0/Arbor-Check.exe)
- [Latest release](https://github.com/polarvapourer/Arbor-Check/releases/latest)

## Setup

1. Install Python 3.10 or newer and check it with `python --version`.
2. Install the libraries with `pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0`.

No account, API key or `.env` file is needed.

## Run

- `python check.py` trains a tiny network, runs both factorisations and prints the largest difference between their image scores.
- `python test_arbor.py` runs the self-checks.

## What you should see

With the same deterministic starting point the difference is 0.0000. With a random starting point it is about 0.09, and a control without the scaling gives about 0.08.

## Limits

One small network, one layer, one random seed for the network, and only the first layer. This is a learning exercise and not a reproduction of the paper's experiments.

## References

Johannes, B. and Dyballa, L. (2026). Discovering circuits by factorizing weight-activation products. arXiv. Available at: [Discovering circuits by factorizing weight-activation products Paper](https://arxiv.org/abs/2612.13196v1)

## License

MIT. See the [`LICENSE`](https://github.com/polarvapourer/Arbor-Check?tab=MIT-1-ov-file#).