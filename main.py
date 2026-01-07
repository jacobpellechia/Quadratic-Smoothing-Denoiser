import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import librosa
import soundfile as sf

def get_bidiagonal_matrix(n):
    D = np.zeros((n-1, n))
    for i in range(n-1):
        D[i, i]   = -1
        D[i, i+1] =  1
    return D

def formulation(x_cor, deltas):
    """
    inputs: 
        corrupted signal x_cor
        deltas: iterable of delta values to sweep
    output: 
        deltas: a np.array of deltas used
        f1_vals: np.array of data-fit term vals
        phi_vals: np.array of smoothing term vals
        x_solutions:  list of np.arrays, x per delta
   """

    # length of corrupted signal 
    n = len(x_cor) 

    # Decision variable vector x 
    x = cp.Variable(n)

    # sweepable parameter delta to find optimal weight for bi-criterion problem
    delta = cp.Parameter(nonneg=True)
    
    # objective functions
    f1 = cp.sum_squares(x - x_cor)       # Distance between variable and corrupt signal with 2 norm
    D = get_bidiagonal_matrix(n)
    phi_quad = cp.sum_squares(D @ x)   # Quadratic Smoothing Function with 2 norm, ``@`` for matrix-matrix and matrix-vector multiplication.

    constraints = []

    objective = cp.Minimize(f1 + delta * phi_quad) # Weighted sum objective: f1(x) + delta * phi_quad(x)
    prob = cp.Problem(objective, constraints)

    # perform delta sweep
    f1_vals = []
    phi_vals = []
    x_solutions = []

    for d in deltas:
        delta.value = d
        prob.solve(solver=cp.OSQP)

        if prob.status not in ["optimal", "optimal_inaccurate"]:
            # You can handle infeasible/failed solves however you like
            f1_vals.append(np.nan)
            phi_vals.append(np.nan)
            x_solutions.append(None)
        else:
            f1_vals.append(f1.value)
            phi_vals.append(phi_quad.value)
            x_solutions.append(x.value.copy())

    return deltas, np.array(f1_vals), np.array(phi_vals), x_solutions

if __name__ == "__main__":
    # create input signals
    x = np.arange(0, 10, 0.05) #arange(start, end, step)
    input = np.sin(x) + 8 * np.sin(x) + 5.1 * np.cos(x)
    noise = np.random.normal(0, 0.8, len(input)) # Guassian noise
    input_noisy = input + noise + noise + noise
    sr = 44100


    audio_path = ""
    if os.path.exists(audio_path):
        input, sr = librosa.load(audio_path, sr=None, mono=True)     # sr=None keeps original sampling rate; mono=True mixes to mono
        noise = np.random.normal(0, 0.8, len(input)) # Guassian noise
        input_noisy = input + noise
        max_seconds = 1# adjust as you like
        max_len = int(max_seconds * sr)
        if len(input_noisy) > max_len:
            input_noisy= input_noisy[:max_len]
            input = input[:max_len]
        x = np.arange(len(input_noisy)) / sr

    # plot signal and signal with added noise on one graph
    plt.plot(x, input, label='Original signal', alpha=0.5) # alpha is the y axis label step size
    plt.legend()
    plt.show()

    # plot signal and signal with added noise on one graph
    plt.plot(x, input_noisy, label='Signal with Noise', alpha=0.5) # alpha is the y axis label step size
    plt.legend()
    plt.show()

    # pick deltas
    deltas = np.logspace(-3, 3, 61) 

    # Solve optimization problem across a delta sweep
    deltas, f1_vals, phi_vals, x_solutions = formulation(input_noisy, deltas)
    # print correlation between original (no noise added) and output for each delta
    best_delta = [0]
    best_correlation = 0# float("inf")
    least_norm = float("inf")
    for d, soln, f1_val, phi_val in zip(deltas, x_solutions, f1_vals, phi_vals):
        plt.plot(np.arange(len(input_noisy)), soln, label=f"delta = {d}") # t=len(noisy_signal)
        # correlation = np.correlate(input, soln, mode='valid') # correlation
        correlation = np.dot(input, soln) / (np.linalg.norm(input)*np.linalg.norm(soln)) # cosine similarity
        # correlation = np.sqrt(np.mean((soln - input)**2)) # root mean standard error
        # correlation = 10*np.log10(np.sum(input**2) / np.sum((input - soln)**2)) # signal-to-noise ratio
        # correlation = np.linalg.norm(input, soln) # norm

        print('the correlation between the output given delta='+ str(d) + ', and the original input was', correlation)
        # save the delta that is the best fit
        #if correlation > best_correlation:
        if np.linalg.norm((np.array((f1_val, phi_val)) - np.array((0,0)))**2) <= least_norm:
            least_norm = np.linalg.norm((np.array((f1_val, phi_val)) - np.array((0,0)))**2)
            best_delta[0] = d
            best_correlation = correlation
    print("the best value for delta is", best_delta[0], "with correlation", best_correlation)

    # Example: plot trade-off curve in (f1, phi) space
    plt.figure()
    plt.plot(f1_vals, phi_vals, "-o", markersize=3)
    plt.xlabel(r"$f_1 = \|x - x_{\mathrm{cor}}\|_2^2$")
    plt.ylabel(r"$\phi = \|Dx\|_2^2$")
    plt.title(r"$\text{Data-fit vs smoothing } (\delta \text{sweep})$")
    plt.tight_layout()
    plt.show()

    # Plot x hat for the best value of delta or a few values of delta
    plt.figure()
    deltas_to_plot = best_delta
    deltas, f1_vals, phi_vals, x_solutions = formulation(input_noisy, deltas=deltas_to_plot)
    # t = np.arange(len(input_noisy))
    plt.plot(np.arange(len(input_noisy)), x_solutions[0], label=f"delta = {best_delta[0]}") # t=len(noisy_signal)
    plt.title(r"$\text{Best } \delta (\text{Cosine similarity})$")
    plt.legend()
    plt.show()

    # Save denoised signals as audio files
    for d, soln in zip(deltas, x_solutions):
        if soln is None:
            continue
        max_val = np.max(np.abs(soln))
        x_out = soln / max_val if max_val > 0 else soln
        sf.write(f"denoised_delta_{d}.wav", x_out, samplerate=sr) # rm sf if not a librosa 
        print('saved outputs as audio files')
