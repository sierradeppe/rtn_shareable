import os
import h5py
import hdf5plugin
import numpy as np
from pathlib import Path
from joblib import Parallel, delayed
import astropy.io.fits as fits
from fast_histogram.histogram import histogram1d


def noise_cube_stack(
    dark_list, savename, savedir, dn_per_bin, det_size, edgecut=15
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

    for i in dark_list:
        print(f"Condensing {i} ...")
        hdu = open_file(i)
        # Takes out edge pixels
        bad = np.zeros((det_size[0], det_size[1]))
        bad[
            0 + edgecut : det_size[0] - edgecut, 0 + edgecut : det_size[1] - edgecut
        ] = 1
        stack = hdu * bad

        # Gets the values for one run for each of the pixels
        rtn_cube = noise_cube(stack, dn_per_bin)
        rtn += rtn_cube

    if len(rtn.shape) == 4:
        rtn_final = rtn[0]
    elif len(rtn.shape) == 3:
        rtn_final = rtn
    else:
        return 'Wrong size array' 

    print(f"Completed, saving file to {savedir}")
    os.makedirs(savedir, exist_ok=True)
    name = f"cube_{savename}_{dn_per_bin}DN"  # dark_list
    print(f"Saving file as {name}.fits")
    fits.writeto(f"{savedir}/{name}.fits", rtn_final, overwrite=True)

def noise_cube(stack, dn_per_bin):
    """Outputs k(+2) x det_size array"""

    # Reshape for easy use in multiprocessing
    unstack = stack.reshape(stack.shape[0], -1).T

    task = [delayed(indie_pix)(x, dn_per_bin) for x in unstack]
    rtn = Parallel(n_jobs=10, verbose=2)(task)
    rtn = np.asarray(rtn).T
    k = 2048 / dn_per_bin + 1  # Number of bins the histogram has

    return rtn.reshape(int(k), stack.shape[1], stack.shape[2])


def indie_pix(pix, dn_per_bin, n_samp=100):
    """Returns histogram, read noise, and read noise error
    for a single pixel.
    """

    k = int(2048 / dn_per_bin + 1)  # Number of bins the histogram has
    n = histogram1d(
        pix,
        bins=k,
        range=(-1024 - dn_per_bin / 2, 1024 + dn_per_bin / 2),
    )  # Histogram

    return n

def open_file(filepath):
    if Path(filepath).suffix == '.fits':
        hdr = fits.open(filepath)
        return hdr[0].data
    elif Path(filepath).suffix == '.hdf5':
        f = h5py.File(filepath,'r')
        return f['dark/subtracted'][:]
    else:
        return 'Error: Could not open files due to unrecognizable file type. Expected .hdf5 or .fits'