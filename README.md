# Quantum Option Pricing using Quantum Amplitude Estimation (QAE)

Implementation and experimental reproduction of convergence experiments from:

> “Quantum Computing for Multidimensional Option Pricing: End-to-End Pipeline”

GitHub Repository:

https://github.com/MrKrishnabhagat/quantum-option-pricing-pipeline

This repository contains multiple iterative implementations exploring:

- Classical Monte Carlo (CMC)
- Quantum Amplitude Estimation (QAE)
- Quantum Accelerated Monte Carlo (QAMC)
- Normal Inverse Gaussian (NIG) distributions
- Cosine-series density reconstruction
- Multidimensional option pricing
- Gaussian copulas
- Spread and basket option pricing

The repository evolves through multiple experimental implementations, progressing from coefficient estimation experiments to a full multidimensional pricing pipeline.

---

# Project Evolution

Each script represents a different iteration and stage of development while reproducing and validating the methodology discussed in the paper.

The files intentionally preserve intermediate experimental versions for:

- learning,
- debugging,
- convergence validation,
- and methodological comparison.

---

# Implementations

## `test1.py`

### Figure 4 Convergence Reproduction

Focus:

- Reproduces convergence experiments from Figure 4
- Estimates cosine-series coefficients
- Compares:
  - Classical Monte Carlo
  - Quantum Amplitude Estimation

Main Features:

- NIG density implementation
- Cosine basis functions
- Riemann-sum references
- Statistical repetition experiments
- O(1/sqrt(N)) vs O(1/N) convergence comparison

Purpose:

- Validate theoretical convergence claims.

---

## `test2.py`

### Multidimensional Option Pricing

Focus:

- Extends coefficient estimation into multidimensional pricing.

Main Features:

- Marginal density reconstruction
- Basket/spread option pricing
- Continuous NIG sampling
- Grid-based pricing
- QAE pricing approximation

Purpose:

- Build the first end-to-end pricing framework.

---

## `test3.py`

### Full QAMC Pipeline with Gaussian Copulas

Focus:

- Implements the complete multidimensional pricing pipeline.

Main Features:

- Gaussian copula dependence modeling
- Joint distribution construction
- Multidimensional pricing
- Basket and spread options
- Full density reconstruction pipeline
- Classical vs quantum pricing comparison

Purpose:

- Closest implementation to the complete methodology proposed in the paper.

---

## `test5.py`

### Final Corrected Implementation

Focus:

- Corrects convergence/reference inconsistencies discovered during experimentation.

Main Features:

- Improved target/reference comparison
- Correct grid-based pricing logic
- Stable convergence behavior
- Better experimental consistency
- Faster approximate NIG sampling

Purpose:

- Final refined implementation reproducing the paper’s convergence behavior more accurately.

---

# Theory

The project compares:

## Classical Monte Carlo

Convergence:

O(1/sqrt(N))

Monte Carlo methods estimate expectations through random sampling and exhibit square-root convergence behavior.

---

## Quantum Amplitude Estimation

Convergence:

O(1/N)

Quantum Amplitude Estimation theoretically provides quadratic speedup over classical Monte Carlo approaches.

---

# Features

- NIG probability density implementation
- Cosine-series density estimation
- Classical Monte Carlo simulation
- Simulated Quantum Amplitude Estimation
- Quantum Accelerated Monte Carlo experiments
- Gaussian copula modeling
- Multidimensional pricing
- Spread option pricing
- Basket option pricing
- Convergence analysis
- Figure reproduction experiments
- Statistical averaging and benchmarking

---

# Repository Structure

```text
.
├── test1.py
├── test2.py
├── test3.py
├── test5.py
├── README.md
└── requirements.txt
```

---

# Setup Guidelines

## 1. Clone the Repository

```bash
git clone https://github.com/MrKrishnabhagat/quantum-option-pricing-pipeline.git
cd quantum-option-pricing-pipeline
```

---

## 2. Create a Virtual Environment (Optional)

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

---

## 3. Install Dependencies

Install all required packages using:

```bash
pip install -r requirements.txt
```

Main dependencies include:

- numpy
- scipy
- pandas
- plotly
- myqlm

---

# Running Experiments

## Figure 4 Convergence

```bash
python test1.py
```

---

## Multidimensional Pricing

```bash
python test2.py
```

---

## Full Pipeline with Copulas

```bash
python test3.py
```

---

## Final Corrected Implementation

```bash
python test5.py
```

---

# Stocks Used

The implementations include calibrated parameter sets for:

| Stock           | Ticker |
| --------------- | ------ |
| AXA             | CS.PA  |
| Credit Agricole | ACA.PA |
| Michelin        | ML.PA  |

---

# Expected Results

The experiments reproduce the qualitative behavior discussed in the paper:

| Method                       | Convergence  |
| ---------------------------- | ------------ |
| Classical Monte Carlo        | O(1/sqrt(N)) |
| Quantum Amplitude Estimation | O(1/N)       |

demonstrating the theoretical quadratic improvement of QAE/QAMC methods over traditional Monte Carlo approaches.

---

# Important Notes

- The repository simulates QAE/QAMC behavior rather than executing on real quantum hardware.
- Focus is placed on:
  - convergence behavior,
  - numerical validation,
  - density reconstruction,
  - multidimensional pricing,
  - and experimental reproduction.
- Some implementations intentionally preserve intermediate experimental iterations for learning and comparison purposes.

---

# Reference

Julien Hok and Alvaro Leitão,

“Quantum Computing for Multidimensional Option Pricing: End-to-End Pipeline”

arXiv:2601.04049v1

---

# Future Work

Potential future extensions:

- Real quantum backend integration
- Hardware-efficient QAE variants
- Live market calibration
- Higher-dimensional pricing
- Additional copula models
- Fourier-based pricing
- GPU acceleration
- Quantum circuit implementations
- Hybrid classical-quantum workflows

---

# Notes

- Make sure Python 3.8+ is installed.
- Plotly figures and convergence plots are generated automatically during execution.
- Experimental implementations may differ slightly while exploring convergence behavior and numerical stability.

---

Feel free to contribute, experiment, or raise issues.
