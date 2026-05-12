import os
import h5py
import hdf5plugin
import numpy as np
from pathlib import Path
import astropy.io.fits as fits
from multiprocessing import Pool
from fast_histogram.histogram import histogram1d


def noise_cube_stack(
    dark_list, savename, savedir, readnoise, dn_per_bin, det_size, edgecut=15
):
    """Finds each item of list and create noise cube.

    First k items of noise cube include the histograms.
    Half of the rest is read noise for each run.
    Rest is the read noise error for each run.
    """

    k = int(2048 / dn_per_bin + 1)  # Number of bins the histogram has
    rtn = (
        np.zeros((k, det_size[0], det_size[1])),
    )

    if readnoise:
        rn, rn_err = (
            np.zeros((len(dark_list), det_size[0], det_size[1])),
            np.zeros((len(dark_list), det_size[0], det_size[1])),
        )

    j = 0

    for i in dark_list:
        print(f"Condensing {i} ...")
        if Path(i).suffix == '.fits':
            hdr = fits.open(i)
            hdu = hdr[0].data
        elif Path(i).suffix == '.hdf5':
            f = h5py.File(i,'r')
            hdu = f['dark/subtracted'][:]
        else:
            return 'Error: Could not open files due to unrecognizable file type. Expected .hdf5 or .fits'
        # Takes out edge pixels
        bad = np.zeros((det_size[0], det_size[1]))
        bad[
            0 + edgecut : det_size[0] - edgecut, 0 + edgecut : det_size[1] - edgecut
        ] = 1
        stack = hdu * bad

        # Gets the values for one run for each of the pixels
        rtn_cube = noise_cube(stack, readnoise, dn_per_bin)

        if readnoise:
            rtn += rtn_cube[0:k]
            rn[j] = rtn_cube[k : k + 1]
            rn_err[j] = rtn_cube[k + 1 :]
        else:
            rtn += rtn_cube
        j += 1

    if readnoise:
        rtn_final = np.concatenate((rtn, rn, rn_err))
    else:
        if len(rtn.shape) == 4:
            rtn_final = rtn[0]
        elif len(rtn.shape) == 3:
            rtn_final = rtn
        else:
            return 'Wrong size array' 

    print(f"Completed, saving file to {savedir}")
    os.makedirs(savedir, exist_ok=True)
    name = f"cube{j}_{savename}_rdns{readnoise*1}_{dn_per_bin}DN"  # dark_list
    print(f"Saving file as {name}.fits")
    fits.writeto(f"{savedir}/{name}.fits", rtn_final, overwrite=True)


def noise_cube(stack, readnoise, dn_per_bin):
    """Outputs k(+2) x det_size array"""

    # Reshape for easy use in multiprocessing
    unstack = stack.reshape(stack.shape[0], -1).T
    unstacked = [(x, readnoise, dn_per_bin) for x in unstack]
    # Multiprocessing part of things
    with Pool() as pool:
        rtn = pool.starmap(indie_pix, unstacked)
    rtn = np.asarray(rtn).T
    k = 2048 / dn_per_bin + 1  # Number of bins the histogram has
    if readnoise:
        k = k + 2

    return rtn.reshape(int(k), stack.shape[1], stack.shape[2])


def indie_pix(pix, readnoise, dn_per_bin, n_samp=100):
    """Returns histogram, read noise, and read noise error
    for a single pixel.
    """

    k = int(2048 / dn_per_bin + 1)  # Number of bins the histogram has
    n = histogram1d(
        pix,
        bins=k,
        range=(-1024 - dn_per_bin / 2, 1024 + dn_per_bin / 2),
    )  # Histogram

    if readnoise:
        rn, rn_err = readnoise_map(pix, n_samp)  # Read Noise plus Error
        noise = np.zeros(k + 2)  # Two extra for rn and rn_err
        noise[0:k] = n
        noise[k] = rn
        noise[k + 1] = rn_err

        return noise

    return n

## If readnoise=true for the rest of the code

def readnoise_map(pix, n_samp):
    """Returns root mean square of the values and the read noise error
    associated with it using bootstrapping
    """

    rn = np.sqrt(np.mean(pix**2))  # RMS
    rn_err = bootstrap(pix, rms, n_samp)  # Estimates error

    return rn, rn_err


def bootstrap(data, stat, n_samp):
    """Bootstraps a set of data for a given amount of samples and uses
    whatever statistic needed
    """

    x = data.shape[0]
    # Random selection of index values
    samp_idx = np.random.choice(np.linspace(0, x - 1, x), x * n_samp)
    # Reshapes it so each row represents a new bootstrap sample
    fake_stack = data[samp_idx.reshape(n_samp, x).astype(int)]
    # Gets distribution using statistic given on each row
    samp_dist = stat(fake_stack, axis=1)

    return np.std(samp_dist)


def rms(matrix, axis):
    """Finds the rms of a matrix along any axis"""

    return np.sqrt(np.mean(matrix**2, axis=axis))