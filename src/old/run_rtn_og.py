import warnings
import numpy as np
from tqdm import tqdm
import scipy.signal as sig
import astropy.io.fits as fits
from joblib import Parallel, delayed
from astropy.modeling import models, fitting
from multiprocessing import Pool, Manager, Process
from fast_histogram.histogram import histogram1d


def rtn(cube, threshold1, dn_per_bin=8, dark_list=None, threshold2=0):
    """Takes an input of a noisecube and creates an array with all
    flagged RTN values and their respective amplitudes and frequencies.
    """

    # Processes different types of data
    if type(cube) == str:  # noqa: E721
        # Get DN from name
        dn_per_bin = int(cube.split("_")[-1].split("DN")[0])
        hdr = fits.open(cube)
        hdu = hdr[0].data
    else:
        hdu = cube

    # Reshape for easy use in multiprocessing
    unstack = hdu.reshape(hdu.shape[0], -1).T
    unstack_idx = np.linspace(
        0, hdu.shape[1] * hdu.shape[2] - 1, hdu.shape[1] * hdu.shape[2]
    )

    task = [delayed(find_rtn)(x, dn_per_bin, threshold1) for x in unstack]
    rtn_map = Parallel(n_jobs=-1, verbose=2)(task)

    # Make the RTN into an array so it can be manipulated properly
    rtn_map = np.array(rtn_map)

    print(f"The percentage of RTN is {100*np.mean(rtn_map)} %")

    # Outputs percentages , amplitude, and frequency
    # return rtn_map[:, 0], rtn_map[:, 1], rtn_map[:, 2]
    return rtn_map


def find_rtn(
    pix, dn_per_bin, threshold1, dark_list=None, pix_idx=None, threshold2=None
):
    """This function finds RTN for individual pixels using the peak
    finding method and read noise detection.
    """

    k = int(2048 / dn_per_bin + 1)  # Number of bins the histogram has
    n = pix[:k]  # First section of cube that contains the histogram
    peak = find_peaks(n, threshold1)  # Finds if data has 3 or more peaks

    # Not RTN
    if not peak:
        return False
        # return False, 0, 0

    # If there is no read noise to analyze
    if len(pix) == k:
        a, f = find_af(n)
        return True
        # return True, a, f

    rn = pix[k : int(k + ((len(pix) - k) / 2))]  # read noise from n
    rn_err = pix[int(k + ((len(pix) - k) / 2)) :]  # read noise error from n
    readnoise = find_read_noise(
        dark_list, pix_idx, rn, rn_err, threshold1, threshold2, k
    )

    # Not RTN
    if not readnoise:
        return False
        # return False, 0, 0

    # Found RTN
    a, f = find_af(n)
    return Truex
    # return True, a, f


def find_peaks(n, threshold1):
    """This function specifically finds RTN using a peak finding method
    and returns if there is RTN or not
    """

    # Finds all local maxima and their counts
    # at that value above a threshold
    maxims = sig.find_peaks(n)[0]
    maxims = maxims[n[maxims] > threshold1]
    max_counts = n[maxims][n[maxims] > threshold1]
    m = len(max_counts)  # Number of peaks
    if m < 3:
        return False

    # Finds if the peaks are increasing and decreasing
    peakIDX = 0
    # What index the increasing sequence ends
    while peakIDX < m - 1 and max_counts[peakIDX] < max_counts[peakIDX + 1]:
        peakIDX += 1
    # If first or last element then not a peak
    if peakIDX == 0 or peakIDX == m - 1:
        return False
    # Rest of the values are decreasing
    while peakIDX < m - 1:
        if max_counts[peakIDX] <= max_counts[peakIDX + 1]:
            return False
        peakIDX += 1

    return True


def find_read_noise(
    dark_list, pix_idx, rn, rn_err, threshold1, threshold2, k, n_samp=1000
):
    """This function looks for RTN after it is determined that there is
    a triple peak using read noise calculations. n_samp is 5000 by
    choice, can be changed to another value.
    """

    dn_per_bin = 2048 / (k - 1)
    # Find the change in read noise states between each run
    change = abs((rn[1:] - rn[: len(rn) - 1]) / rn_err[: len(rn) - 1])
    # Bootstrap a distribution of read noise changes
    val = np.random.choice(change, len(change) * n_samp).reshape(n_samp, len(change))
    dist = np.mean(val, axis=1)

    # Find one sided p-value from distribution stating that a certain
    # threshold is as or more extreme than the distribution
    pval = np.mean(dist > threshold2)

    # A confidence level of 99.7% was chosen for the p-value
    alpha = 0.003
    if pval > alpha:
        # Determines if RTN has turned on or off
        # Uses pixel index to find the location of the original data
        x = np.floor(pix_idx / 1024)
        y = pix_idx - x * 1024

        # High state is where the read noise was highest
        high_state = change > threshold2
        idx = np.where(high_state == True)[0]
        # Gets original data and makes histogram
        n = histogram1d(
            get_pix_stack(dark_list, x, y, idx),
            bins=k,
            range=(-1024 - dn_per_bin / 2, 1024 + dn_per_bin / 2),
        )
        # Re-evaluate the new dataset
        peak = find_peaks(n, threshold1)
        return peak
    else:
        return True


def get_pix_stack(dark_list, x, y, idx=None):
    """This function goes back through the original data and gets only
    the values needed by the on off RTN possibilities or all data from
    the given darklist
    """

    runs = np.array(dark_list)
    if idx is not None:
        runs = runs[idx]

    pix = []
    for j, i in enumerate(runs):
        hdr = fits.open(i)
        data = hdr[0].data[:, int(x), int(y)]
        pix.extend(data)

    return pix


def find_af(n):
    """This function determines the amplitude and frequency given a
    pixel's histogram assuming it has three or more peaks
    """

    n_bins = len(n)
    dn_per_bin = int(2048 / (n_bins - 1))
    maxims = sig.find_peaks(n)[0]  # Find local maxima
    # Finds index of central peak and the index of peaks to either side
    center = np.where(n[maxims] == np.max(n[maxims]))
    idxlow, idxhigh = center[0][0] - 1, center[0][0] + 1

    # Amplitude calculation

    # Gets random difference between central peak and both peaks
    # to approximate the amplitude difference since we do not know
    # which values were in that bin
    z1 = np.random.uniform(
        (maxims[center][0] - maxims[idxlow]) * dn_per_bin - dn_per_bin,
        (maxims[center][0] - maxims[idxlow]) * dn_per_bin + dn_per_bin,
    )
    z2 = np.random.uniform(
        (maxims[idxhigh] - maxims[center][0]) * dn_per_bin - dn_per_bin,
        (maxims[idxhigh] - maxims[center][0]) * dn_per_bin + dn_per_bin,
    )
    amp = np.mean((z1, z2))

    # Frequency calculations

    # Uses Gaussian fit to estimate central peak and subtract it from
    # the RTN distribution.

    bin_centers = np.arange(n_bins) * dn_per_bin
    bin_centers = bin_centers - (bin_centers[-1] / 2)

    X = 2  # Standard deviations to choose Gaussian

    # Finds bins that can estimate the Gaussian
    bin_range_idx_low = int(maxims[center] - X)
    bin_range_idx_high = int(maxims[center] + X) + 1
    # Finds the counts at the bin range
    bin_center_range = bin_centers[bin_range_idx_low:bin_range_idx_high]
    n_range = n[bin_range_idx_low:bin_range_idx_high]

    # Fit model using the max height of n as the amplitude,
    # m1 as the mean, and dn_per_bin as the standard deviation
    m1 = np.mean(bin_center_range)
    with warnings.catch_warnings():
        g_init = models.Gaussian1D(np.max(n), m1, dn_per_bin)
        fit_g = fitting.LevMarLSQFitter()
        # Fits a Gaussian using the initial model and the bin range
        # as the x values and the n range as the y values
        g = fit_g(g_init, bin_center_range, n_range)

    # The difference between the true value and the estimated central
    # Gaussian is the RTN peaks and divided by everything gets the
    # estimated frequency
    freq = np.sum(n - g(bin_centers)) / np.sum(n)

    if amp < 0 or freq < 0:
        return 0, 0
    else:
        return amp, freq
