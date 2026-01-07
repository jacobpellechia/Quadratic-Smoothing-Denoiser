# Quadratic Smoothing Denoiser (CVXPY + OSQP)

This repo implements a simple convex denoising model using a bi-criterion weighted-sum objective:

\[
\min_x \ \|x - x_{\mathrm{cor}}\|_2^2 + \delta \|Dx\|_2^2
\]

- The first term fits the denoised signal `x` to the corrupted signal `x_cor` (least-squares).
- The second term penalizes rapid changes in `x` using a first-difference (bidiagonal) operator `D`, encouraging smoothness.
- Sweeping `\delta` traces out a trade-off curve between data-fit and smoothness (a standard scalarization approach for multi-objective convex problems). :contentReference[oaicite:0]{index=0}

The optimization problem is convex and is solved with CVXPY, using OSQP for the quadratic program. :contentReference[oaicite:1]{index=1}


## Project Structure

```text
.
├── main.py
├── requirements.txt
└── README.md
```

## Installation
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt


## Denoise 
The default setting is to denoise a sin wave generated with NumPy. Just run **python main.py**
You should see:
- A plot of the original signal
- A plot of the noisy signal
- A trade-off curve in (f1, phi) space
- A plot of the best delta reconstruction
- One or more denoised_delta_*.wav files written to disk

If you want to denoise your own audio file, set audio_path = "path/to/your/audio/file" and if it's a valid path it will run on it. 

## Reference
Stephen Boyd and Lieven Vandenberghe, Convex Optimization, Cambridge University Press, 2004.

