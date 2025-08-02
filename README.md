# MLOps Linear Regression Pipeline

This project implements a complete MLOps workflow using `LinearRegression` on the California Housing dataset.

## Features

- Linear Regression model training
- Manual quantization using NumPy
- Docker container for model prediction
- GitHub Actions for CI/CD

## Project Structure

- `src/`: Source code (training, quantization, prediction)
- `tests/`: Unit tests
- `.github/workflows/`: CI/CD setup

## Comparison Table

| Metric     | Value     |
|------------|-----------|
| R² Score   | > 0.5     |
| MSE Loss   | ~0.50     |
| Model Size | ~10 KB    |
| Quantized | Yes        |
| Dockerized | Yes       |

## Running Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
python src/quantize.py
python src/predict.py
```

## Docker

```bash
docker build -t mlops-lr .
docker run mlops-lr
```
