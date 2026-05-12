import glob
import h5py
import random
import hdf5plugin
import numpy as np
import pandas as pd
from astropy.io import fits
import scipy.stats as stats
# import src.rtn.sim as sim
from sklearn import metrics
from astropy.io import fits
# import src.rtn.search as search
from . import sim
import matplotlib.pyplot as plt
# import ET_code.eventlist as evtlst
from joblib import Parallel, delayed
from fast_histogram import histogram1d
# import old.run_rtn_og as run_rtn
# import old.hist_og as histogram_rtn

HIST_BINS = 10245
HIST_RANGE = (-1024, 1024)

def filter_emcee(darks, darks_pdf, n_filters, savename=None, return_result=False):
    frames=darks.shape[0] # 5000

    length = len(darks.reshape(frames, -1).T)

    amplitude, frequency = np.arange(2,15,0.25), np.arange(0.01,0.5,0.01)
    target = np.random.randint(2,size=(int(length))) # 0 or 1

    target_amp = target * np.random.choice(amplitude, size = (int(length)))
    target_freq = target * np.random.choice(frequency, size = (int(length)))

    # print("[DEBUG] Starting threshold estimation")
    # th_sum = thresholds(darks_pdf, frames, target_amp, target_freq)
    # print(f"[DEBUG] Threshold estimation complete")

    print("[DEBUG] Starting parallel processing for pixel testing")

    result, th_sum = test_method_th(darks_pdf, frames, target_amp, target_freq)
    result = np.array(result)
    print("[DEBUG] Finished parallel processing for pixel testing")

    print(f"[DEBUG] result shape: {result.shape}")

    badmask = (result>th_sum).reshape(darks.shape[1], darks.shape[2])
    badwrap = (result>th_sum).reshape(darks.shape[1], darks.shape[2]).astype(int)
    print(f"Initial detected RTN percentage: {np.mean(badmask)*100:.2f}%")

    for i in range(n_filters-1):

        # Take out pixels from the previous mask, and make a new pdf based on those
        new_dark = darks[np.broadcast_to(badmask, (frames, *badmask.shape))]
        new_dark_pdf = pdf(new_dark)

         # Estimate threshold for result2
        new_th_sum = thresholds(new_dark_pdf, frames, target_amp, target_freq)
        print(f"Threshold sum {i+2} of {new_th_sum} used") 

        # Parallel process finding rtn over all pixels again, this keeps the positions the same
        result2 = test_method_th(new_dark_pdf, frames, target_amp, target_freq)

        # Find all pixels above new threshold and flag them to create a new badmask
        # If a value was False previously, it will be False here
        # If a value was True either time, it will be True here
        badmask &= (result2>new_th_sum).reshape(darks.shape[1], darks.shape[2])
        print(f"Next detected RTN percentage: {np.mean(badmask)*100:.2f}%")
        badwrap += badmask.astype(int)

    print(f"Final detected RTN percentage: {np.mean(badmask)*100:.2f}%")

    # If you want to print out the pdf, you can use sim=True, otherwise it will only give the mask
    if return_result:
        if n_filters > 1:
            return result2, new_dark_pdf
        else:
            return result, darks_pdf
    
    if savename is not None: np.save(savename, badmask)

    return badmask, badwrap


def thresholds(pixel_pdf, frames, target_amp, target_freq):
    '''thresholds is a function that returns an average threshold for the rtn_finder values
    pixel_pdf - 1d array ; probability density function made with darks (see get_data)
    frames - int ; total number of frames in stack
    mid_cut - float [optional] ; DN cut for the amplitude distance of RTN to search for
    '''
    # Makes a fake stack with no RTN in 100 x 100 pixel array
    # fake_stack = sim.fake_data(pixel_pdf, 0, 0, (100, 100), frames)
    # darks_pix = fake_stack.reshape(frames, -1).T

    # Parallel Processing this fake data
    task = [
        delayed(test_sim)(amp, freq, pixel_pdf, frames)
        for amp, freq in zip(target_amp, target_freq)
    ]

    results = Parallel(n_jobs=20, verbose=30)(task)

    return np.mean(results) # np.std(result)


def fake_data(dark_pdf, amplitude, frequency, det_size, frames):
    amplitude, frequency = 0, 0
    noisemap = np.random.choice(
        np.linspace(*HIST_RANGE, HIST_BINS),
        p=dark_pdf,
        size=(2 * frames, det_size[0], det_size[1]),
    )
    # noisemap = np.random.choice(
    #     np.linspace(-300, 300, int(frames / 2)),
    #     p=dark_pdf,
    #     size=(2 * frames, det_size[0], det_size[1]),
    # )
    freqmap = np.random.rand(2 * frames, det_size[0], det_size[1])
    RTN_amp = (
        np.logical_and(freqmap >= frequency / 2, freqmap < frequency) * -amplitude
    ) + ((freqmap < frequency / 2) * amplitude)
    RTN_map = noisemap + RTN_amp

    rand_idx = np.sort(
        np.random.choice(np.arange(0, 2 * frames, 1), frames, replace=False)
    )
    fake_pix = RTN_map[rand_idx]

    return fake_pix


NORMALIZING_FACTOR = 1 / np.sqrt(2 * np.pi)
def Gaussian1d(x, mu, std, amplitude):
    c = amplitude * NORMALIZING_FACTOR / std
    # return amplitude * np.exp(-0.5 * ((x - mu) / std) ** 2) 
    return c * np.exp(-0.5 * ((x - mu) / std) ** 2)

def Gaussians(n_peaks, x, guesses):
    # return amplitude * np.exp(-0.5 * ((x - mu) / std) ** 2) 
    g = Gaussian1d(x, guesses[0], guesses[1], guesses[2])
    for i in range((n_peaks-1)//2):
        g += Gaussian1d(x, guesses[0]+guesses[0+i*3], guesses[1+i*3], guesses[2+i*3])
        g += Gaussian1d(x, guesses[0]-guesses[0+i*3], guesses[1+i*3], guesses[2+i*3])

    return g

def pdf(darks_adu):
    '''pdf is a function to make the probability density function from dark data
    darks_adu - 3d array ; pixel values, n x n detector with f frames (see get_data)
    '''
    # Make histogram fromd data, chose values based on -1024 - 1024 ADU space and 0.2 DN/bin
    data_points = histogram1d(
        darks_adu.flatten(), bins=HIST_BINS, range=HIST_RANGE
    )

    # Make pdf by dividing all points by total pixel values
    data_points_pdf = data_points / np.sum(data_points)

    return data_points_pdf

def log_likelihood(theta, n_peaks, x, y, yerr):
    mean, std, amp, *extras = theta
    # model = x_peak_gaussian(n_peaks, x, mean, std, amp)
    model = Gaussians(n_peaks, x, [mean, std, amp, extras])
    # sigma2 = np.clip(yerr,1e-8,None) ** 2 + model ** 2
    return -0.5 * np.sum((y - model) ** 2)


def log_prior(theta):

    mean, std, amp, *extras = theta
    extras = np.array(extras)

    if -300 < mean < 300 and 1 < std < 100 and 0 < amp < 20000 and np.all((10 < extras[0::3]) & (extras[0::3] < 300)) and np.all((0 < extras[1::3]) & (extras[1::3] < 2000)) and np.all((0 < extras[2::3]) & (extras[2::3] < 20000)):
        return 0.0
    return -np.inf


def log_probability(theta, n_peaks, x, y, yerr):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, n_peaks, x, y, yerr)


def run_emcee(pix, n_peaks, x, y, yerr):
    import emcee

    m_true = np.mean(pix)
    s_true = np.std(pix)
    a_true = 5000
    artn_true = 50
    stdrtn_true = 3
    peakrtn_true = 1000

    params = (n_peaks - 1) // 2
    initial = [m_true, s_true, a_true]

    for i in range(params):
        initial.append(artn_true)
        initial.append(stdrtn_true)
        initial.append(peakrtn_true)
        artn_true += 50

    initial = np.array(initial)
    
    pos = initial + 1e-1 * np.random.randn(64,3*params + 3) 
    nwalkers, ndim = pos.shape

    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_probability, args=(n_peaks, x, y, yerr)
    )

    sampler.run_mcmc(pos, 1000, progress=True)

    samples = sampler.get_chain()
    flat_samples = sampler.get_chain(discard=100, thin=15, flat=True)

    return samples, flat_samples, ndim, params


def get_guesses(flat_samples, params):
    guesses = []
    for i in range(params+1):
        guesses.append(np.percentile(flat_samples[:, 3*i], [16, 50, 84])[1])
        guesses.append(np.percentile(flat_samples[:, 3*i+1], [16, 50, 84])[1])
        guesses.append(np.percentile(flat_samples[:, 3*i+2], [16, 50, 84])[1])
    return guesses


def find_fit(pix, x, y, yerr, num_bins=101,pertinent_range=(-150,150),peaks=[1,3,5]):
    chisq = []
    save_model = []
    # n_peaks=3

    for n_peaks in peaks:
        samples, flat_samples, ndim, params = run_emcee(pix, n_peaks, x, y, yerr)

        #extract values from flat samples
        guesses = get_guesses(flat_samples, params)

        save_model.append([n_peaks, samples, flat_samples, ndim, params, guesses])

        bins = np.linspace(*pertinent_range, num_bins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        # x0 = np.linspace(*pertinent_range, num_bins)

        model = Gaussians(n_peaks,bin_centers,guesses)
        pix_hist = np.histogram(pix, bins=bins)

        model_scaled = model * (pix_hist[0].sum() / model.sum())

        chi = stats.chisquare(pix_hist[0], model_scaled, ddof = 3 + 3 * params)
        chisq.append([n_peaks, chi.statistic])

        # print(f"Evaluation for {n_peaks} peaks: {chi.statistic}")
    chisq = np.array(chisq)  # Convert to NumPy array if not already
    best_idx = np.argmin(chisq[:,1])  # Find index of minimum chi-squared
    best_n_peaks = np.argmin(chisq[:,0])

    return np.array(save_model[best_idx][5]), best_n_peaks
        


def new_err(pix, x, y, yerr):
    model_vals, n_peaks = find_fit(pix, x, y, yerr, num_bins=101,pertinent_range=(-150,150),peaks=[3])

    log_likelihood_value = log_likelihood(model_vals, n_peaks, x, pix, yerr)

    return log_likelihood_value


def test_method_th(pixel_pdf, frames, target_amp, target_freq):
    """Inputs:
    test_method_th runs the test_sim function in parallel for each combination of amplitude and frequency and returns rtn finder values, as well as an average threshold for these values
    target - 0 or 1 ; not RTN or RTN
    amplitude - 1d array ; the range of amplitudes to simulate RTN from, if 1
    frequency - 1d array ; the range of frequencies to simulate RTN from, if 1
    samples - 1d array ; pixel values to sample from for fake data
    frames - int ; number of frames taken with the darks that we are sampling from
    ev_per_bin - int ; number of ev per each bin <old method>
    gainval - float ; gain value
    th_sum - float ; added percentage across all bins to cut off any that are below this value <new method>
    dn_per_bin - int ; number of dn per each bin <old method>
    th_freq - int ; number of counts to cut off in a bin if they are below this value <old method>
    """

    task = [
        delayed(test_sim)(amp, freq, pixel_pdf, frames)
        for amp, freq in zip(target_amp, target_freq)
    ]

    results = Parallel(n_jobs=20, verbose=30)(task)

    return results, np.mean(results)


def test_sim(a, f, pixel_pdf, frames):
    fake_stack = fake_data(pixel_pdf, a, f, (1, 1), frames)

    x = np.linspace(-150, 150, 101)
    y = histogram1d(fake_stack, bins=101, range=(-150, 150))
    yerr = np.sqrt(y)

    return new_err(fake_stack, x, y, yerr)