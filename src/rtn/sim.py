import numpy as np
import src.rtn.search as search
from fast_histogram import histogram1d
import src.old.run_rtn_og as run_rtn
import src.old.hist_og as histogram_rtn

HIST_BINS = 10245
HIST_RANGE = (-1024, 1024)

def fake_data(dark_pdf, amplitude, frequency, det_size, frames):
    '''fake_data is a function that creates a fake stack of pixels
    dark_pdf - 1d array ; probability density function made with darks (see get_data)
    amplitude - float ; values in DN corresponding to the distance of RTN from the center
    frequency - float ; ratio corresponding to the amount of RTN that distributes to both peaks
    det_size - tuple ; two dimensions of corresponding fake data
    frames - int ; total number of frames in stack 
    '''

    noisemap = np.random.choice(
        np.linspace(*HIST_RANGE, HIST_BINS),
        p=dark_pdf,
        size=(2 * frames, det_size[0], det_size[1]),
    )

    freqmap = np.random.rand(2 * frames, det_size[0], det_size[1])
    RTN_amp = (
        np.logical_and(freqmap >= frequency / 2, freqmap < frequency) * -amplitude
    ) + ((freqmap < frequency / 2) * amplitude)

    RTN_map = noisemap + RTN_amp

    rand_idx = np.sort(
        np.random.choice(np.arange(0, 2 * frames, 1), frames, replace=False)
    )

    return RTN_map[rand_idx]

def test_method(pixel_pdf, target_amp, target_freq, frames):
    """Inputs:
    target - 0 or 1 ; not RTN or RTN
    amplitude - 1d array ; the range of amplitudes to simulate RTN from, if 1
    frequency - 1d array ; the range of frequencies to simulate RTN from, if 1
    samples - 1d array ; pixel values to sample from for fake data
    frames - int ; number of frames taken with the darks that we are sampling from
    """

    th_sum = thresholds(pixel_pdf, frames)

    print("Threshold sum of ", th_sum)

    task = [
        delayed(test_sim)(amp, freq, pixel_pdf, th_sum, frames)
        for amp, freq in zip(target_amp, target_freq)
    ]

    results = Parallel(n_jobs=-1, verbose=30)(task)

    # # New Method
    # new_results = rtn_finder(fake_stack, pixel_pdf, th_sum)

    # # Old Method
    # pix = histogram_rtn.indie_pix(fake_stack, dn_per_bin)
    # old_results = int(run_rtn.find_rtn(pix, dn_per_bin, th_freq)[0])

    return results

def test_sim(a, f, pixel_pdf, th_sum, frames):
    fake_stack = fake_data(pixel_pdf, a, f, (1, 1), frames)

    pix = histogram_rtn.indie_pix(fake_stack, 8)
    old_results = run_rtn.find_rtn(pix, 8, 10)

    new = rtn_results(fake_stack, pixel_pdf, th_sum)
    old = old_results[0]

    return old, new