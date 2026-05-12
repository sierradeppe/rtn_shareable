import h5py
import argparse
import hdf5plugin
import glob
import numpy as np
import pandas as pd
from . import sim
from astropy.io import fits
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from tqdm_joblib import tqdm_joblib
from fast_histogram import histogram1d
import ipywidgets

HIST_BINS = 10245
HIST_RANGE = (-1024, 1024)


def thresholds(pixel_pdf, frames, mid_cut=10, desc="Threshold"):
    fake_stack = sim.fake_data(pixel_pdf, 0, 0, (100, 100), frames)
    darks_pix = fake_stack.reshape(frames, -1).T

    task = [delayed(tot_err)(pix, pixel_pdf, mid_cut=mid_cut) for pix in darks_pix]
    # with tqdm_joblib(tqdm(total=len(darks_pix), desc=desc, leave=False)):
    result = Parallel(n_jobs=-1)(task)

    return np.mean(result)


def filter(darks, darks_pdf, n_filters, savename=None, return_result=False, mid_cut=10):
    frames = darks.shape[0]
    darks_pix = darks.reshape(frames, -1).T

    # Threshold pass 1
    th_sum = thresholds(darks_pdf, frames, desc="Threshold pass 1")

    # Filter pass 1
    task = [delayed(tot_err)(pix, darks_pdf, mid_cut=mid_cut) for pix in darks_pix]
    # with tqdm_joblib(tqdm(total=len(darks_pix), desc="Filter pass 1", leave=False)):
    result = np.array(Parallel(n_jobs=-1)(task))

    badmask = (result > th_sum).reshape(darks.shape[1], darks.shape[2])
    badwrap = (result > th_sum).reshape(darks.shape[1], darks.shape[2]).astype(int)

    for i in range(n_filters - 1):
        if np.sum(badmask) == 0:
            break

        new_dark = darks[np.broadcast_to(badmask, (frames, *badmask.shape))]
        new_dark_pdf = pdf(new_dark)

        # Threshold pass i+2
        new_th_sum = thresholds(new_dark_pdf, frames, desc=f"Threshold pass {i+2}")

        # Filter pass i+2
        task = [delayed(tot_err)(pix, new_dark_pdf, mid_cut=mid_cut) for pix in darks_pix]
        # with tqdm_joblib(tqdm(total=len(darks_pix), desc=f"Filter pass {i+2}", leave=False)):
        result2 = Parallel(n_jobs=-1)(task)

        badmask &= (result2 > new_th_sum).reshape(darks.shape[1], darks.shape[2])
        badwrap += badmask.astype(int)

    if return_result:
        return (result2, new_dark_pdf) if n_filters > 1 else (result, darks_pdf)
    if savename is not None:
        np.save(savename, badmask)
    return badmask, badwrap


def get_data(data_list):
    '''get_data is a function that allows you to input a data_list and receive the darks
    and dark_pdf for a list of dark_data
    data_list - list ; list of dark files to get stacks and pdfs
    '''
    darks_adu = []
    attrs = []

    for file in data_list:
        print(f"Getting data for {file} ...")
        try:
            if "hdf5" in file:
                with h5py.File(file) as hdf:
                    darks_adu.append(hdf["dark/subtracted"][:])
                    attrs.append(hdf["dark/subtracted"].attr)
            elif "fits" in file:
                darks_adu.append(fits.getdata(file))
        except:
            # print(f"Could not get data for {file}, skipping...")
            continue
    
    if len(darks_adu) == 0:
        return False, False, False
        
    # Strings together all darks to make one large concatenated file
    darks_adu = np.concatenate(darks_adu, axis=0)

    # Get pdf of the darks from above 
    darks_pdf = pdf(darks_adu)

    return darks_adu, darks_pdf, attrs


def pdf(darks_adu):
    '''pdf is a function to make the probability density function from dark data
    darks_adu - 3d array ; pixel values, n x n detector with f frames (see get_data)
    '''
    # Make histogram fromd data, chose values based on -1024 - 1024 ADU space and 0.2 DN/bin
    data_points = histogram1d(
        darks_adu.flatten(), bins=HIST_BINS, range=HIST_RANGE
    )

    if np.sum(data_points)==0:
        return False

    # Make pdf by dividing all points by total pixel values
    data_points_pdf = data_points / np.sum(data_points)

    return data_points_pdf


def tot_err(pix, pixel_pdf, th_count=1, mid_cut=10):
    '''tot_err is a function that calculates the estimated error of a pixel
    pix - 1d array ; pixel values from an individual pixel
    pixel_pdf - 1d array ; probability density function made with darks (see get_data)
    th_count - int [optional] ; cut for the frequency of RTN to search for
    mid_cut - float [optional] ; DN cut for the amplitude distance of RTN to search for
    '''

    x = np.linspace(*HIST_RANGE, HIST_BINS)

    pix_hist = histogram1d(pix, bins=len(pixel_pdf), range=HIST_RANGE)
    pdf_plus_error = (pixel_pdf * np.sum(pix_hist)) + np.sqrt(pixel_pdf * np.sum(pix_hist))
    pix_res = pix_hist - pdf_plus_error
    pix_res[(abs(x) < mid_cut) | (pix_res <= th_count)] = 0
    pct_err = (pix_res / np.clip(pdf_plus_error, 1e-16, None)) ** 2

    if np.sum(pct_err) < 1e-16:
        return -16
    else:
        return np.log10(np.sum(pct_err))

def rms(matrix, axis):
    """Finds the rms of a matrix along any axis"""

    return np.sqrt(np.mean(matrix**2, axis=axis))