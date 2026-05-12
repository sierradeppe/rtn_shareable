import glob
import h5py
import hdf5plugin
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from fast_histogram import histogram1d
import src.rtn_analysis.estimators as est
from astropy.modeling import models, fitting

mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.size"] = 16

# Grading groups
s = [0]
ss = [0, 2, 8, 16, 64]
ssl = [0, 2, 8, 16, 64, 10, 18, 72, 80]

acis_rubric = np.array([32, 64, 128, 8, 0, 16, 1, 2, 4])

FIELD_NAMES = [
    ("X", "i2"),
    ("Y", "i2"),
    ("ISLAND", "f4", 9),
    ("GRADE_ACIS", "i4"),
    ("SUM", "f4"),
]


base = r"/storage/group/adf15/default/Astro_X_Ray/HCD_Data/Speedster_data/Speedster550_data/RTN_Analysis"

# Getting Data


def z_score(darks_subbed, darks_robust_std, abs_val=True):
    """Finds the z-score using subtracted dark images (must be subtracted before use)
    and the robust standard deviation found from those subtracted dark images.
    """

    if abs_val:
        return np.abs(darks_subbed / darks_robust_std)

    return darks_subbed / darks_robust_std


def rms(matrix, axis):
    """Finds the rms of a matrix along any axis"""

    return np.sqrt(np.mean(matrix**2, axis=axis))


def get_data(base, detector, test_stand):
    dark_list = glob.glob(f"{base}/{test_stand}/*/{detector}/*.hdf5")
    f = h5py.File(dark_list[0], "r")
    dark_subtracted = f["dark/subtracted"][:]
    dark_std = f["dark/std"][:]

    return (
        dark_subtracted,
        z_score(dark_subtracted, dark_std),
        rms(dark_subtracted, axis=0),
    )


# Making Fake Data


def vals(darks_subbed, rng, cut):
    flat_data = fake_data(darks_subbed, 0, 0, (10, 10)).flatten()

    amp_thought = np.zeros(len(rng) - 1)
    freq_thought = np.zeros(len(rng) - 1)

    rng_cut = np.array(np.where(rng > cut))[0][0] - 1

    for i in range(rng_cut - 1):
        freq_thought[i] = (
            np.sum((flat_data > rng[i]) & (flat_data < rng[i + 1]))
            + np.sum((flat_data < -rng[i]) & (flat_data > -rng[i + 1]))
        ) / (np.sum((flat_data < -rng[-2]) & (flat_data > rng[-2])))
        amp_thought[i] = -np.mean((rng[i], rng[i + 1]))

    amp_thought = amp_thought[freq_thought > 0.0004]
    freq_thought = freq_thought[freq_thought > 0.0004]

    Aval = np.concatenate((amp_thought[::-1], np.arange(45, 100, 1)))
    Fval = np.concatenate(
        (freq_thought[::-1], [freq_thought[0]] * len(np.arange(45, 100, 1)))
    )

    print(f"{len(Aval)} tasks should take around {1.2 * len(Aval) / 16} minutes")

    plt.scatter(Aval, Fval, s=10, color="grey")
    plt.xlabel("Amplitude (DN)")
    plt.ylabel("Frequency (Ratio)")
    plt.title("Simulated Amplitude vs. Frequency plot")

    return Aval, Fval


def fake_data(subtracted_data, A, F, det_size):
    subtracted_flattened = subtracted_data.flatten()
    subtracted_cut = subtracted_flattened[abs(subtracted_flattened) < 45]

    noisemap = np.random.choice(
        subtracted_cut, size=(subtracted_data.shape[0], det_size[0], det_size[1])
    )
    freqmap = np.random.rand(subtracted_data.shape[0], det_size[0], det_size[1])
    RTN_amp = (np.logical_and(freqmap >= F / 2, freqmap < F) * -A) + (
        (freqmap < F / 2) * A
    )
    RTN_map = noisemap + RTN_amp

    return RTN_map


def z_score_sample(sample):
    sample = sample.swapaxes(0, -1)
    shading = est.is_not_outlier(sample, 2)
    mean, std = (
        np.atleast_3d(est.robust_mean(np.asarray(sample * shading))),
        np.atleast_3d(est.trimmed_mad(np.asarray(sample * shading), 0.2)),
    )

    z = (sample - mean) / std

    sample = sample.swapaxes(0, -1)

    return z.swapaxes(0, -1), mean.T[0], std.T[0]


# Getting Cutoffs


def get_od(z_th, zfake, zfake_rtn):
    overlap, distance = 0, 0

    zfake_freq = np.sum(zfake > z_th, axis=0).flatten()
    zfake_freq_rtn = np.sum(zfake_rtn > z_th, axis=0).flatten()

    min_nom, max_nom = np.min(zfake_freq), np.max(zfake_freq)
    min_rtn, max_rtn = np.min(zfake_freq_rtn), np.max(zfake_freq_rtn)

    rng = np.concatenate((zfake_freq, zfake_freq_rtn))

    try:
        n_zfake_freq = histogram1d(
            zfake_freq, range=(np.min(rng), np.max(rng)), bins=100
        )
        n_zfake_freq_rtn = histogram1d(
            zfake_freq_rtn, range=(np.min(rng), np.max(rng)), bins=100
        )
    except ValueError as e:
        return 0, 0

    if min_nom < min_rtn:
        # Cases A, B
        if max_nom > min_rtn:
            # Case A
            overlap = np.sum(n_zfake_freq_rtn[n_zfake_freq > 0]) / np.sum(
                n_zfake_freq_rtn
            )
        else:
            # Case B
            distance = min_rtn - max_nom
    elif min_rtn < min_nom:
        # Cases C, D
        if max_rtn > min_nom:
            # Case C
            overlap = np.sum(n_zfake_freq_rtn[n_zfake_freq > 0]) / np.sum(
                n_zfake_freq_rtn
            )
        else:
            # Case D
            distance = min_nom - max_rtn

    return overlap, distance


def cutoffs(subtracted_data, zfake, rtn_amp, rtn_freq, n_pix, z_th):
    # Makes fake data with an amplitude and frequency
    darksubfake_rtn = fake_data(subtracted_data, rtn_amp, rtn_freq, n_pix)
    zfake_rtn = z_score_sample(darksubfake_rtn)

    overlap = np.zeros(len(z_th))
    distance = np.zeros(len(z_th))

    for i in range(len(z_th)):
        overlap[i], distance[i] = get_od(z_th[i], zfake, zfake_rtn)

    if np.mean(distance) != 0:
        z_cutoff = z_th[distance == np.nanmax(distance)][0]
    else:
        z_cutoff = z_th[overlap == np.nanmin(overlap)][0]

    zfake_freq = np.sum(zfake > z_cutoff, axis=0).flatten()
    zfake_freq_rtn = np.sum(zfake_rtn > z_cutoff, axis=0).flatten()

    min_nom, max_nom = np.min(zfake_freq), np.max(zfake_freq)
    min_rtn, max_rtn = np.min(zfake_freq_rtn), np.max(zfake_freq_rtn)

    if min_nom <= min_rtn:
        # Cases A, B
        if max_nom > min_rtn:
            # Case A
            greaterthan = 1
            f_cutoff = np.max((min_rtn, np.percentile(zfake_freq, 99)))
        else:
            # Case B
            greaterthan = 1
            f_cutoff = min_rtn
    elif min_rtn <= min_nom:
        # Cases C, D
        if max_rtn > min_nom:
            # Case C
            greaterthan = 0
            f_cutoff = np.min((max_rtn, np.percentile(zfake_freq, 1)))
        else:
            # Case D
            greaterthan = 0
            f_cutoff = max_rtn

    return z_cutoff, f_cutoff, greaterthan, rtn_amp, rtn_freq


# Making a Mask


def make_mask(z_scores, z, f, c):
    amp_range = np.sum((z_scores >= z), axis=0)
    if c == 1:
        return amp_range >= f
    else:
        return amp_range <= f


# Eventlists


def get_valid_events(subtracted, th1, mask=None):
    if mask is None:
        mask = np.ones(subtracted.shape[1:], dtype=bool)

    candidate = (subtracted > th1) & mask
    f, r, c = np.where(candidate)

    # All are candidates until proven otherwise
    is_event = np.ones_like(f, dtype=bool)

    top_left_r = r - 1
    top_left_c = c - 1

    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1:
                continue

            is_event &= (
                subtracted[f, top_left_r + i, top_left_c + j] < subtracted[f, r, c]
            )

    return f[is_event], r[is_event], c[is_event]


def make_eventlist(subtracted, frame_idx, row_idx, column_idx, th2):
    islands = np.zeros((frame_idx.shape[0], 9), dtype="f4")
    sum = np.zeros((frame_idx.shape[0],), dtype="f4")
    grades = np.zeros((frame_idx.shape[0],), dtype="i4")

    top_left_r = row_idx - 1
    top_left_c = column_idx - 1
    for i in range(3):
        for j in range(3):
            islands[:, 3 * i + j] = subtracted[
                frame_idx, top_left_r + i, top_left_c + j
            ]

            # is_pass_th2 = (subtracted[f, top_left_r + i, top_left_c + j] > th2[top_left_r + i, top_left_c + j]]) & mask[
            #     top_left_r + i, top_left_c + j]
            # ]

            # Central pixel is automatically included
            if i == 1 and j == 1:
                is_pass_th2 = True
            elif isinstance(th2, float) or isinstance(th2, int):
                is_pass_th2 = (
                    subtracted[frame_idx, top_left_r + i, top_left_c + j] > th2
                )
            else:
                is_pass_th2 = (
                    subtracted[frame_idx, top_left_r + i, top_left_c + j]
                    > th2[top_left_r + i, top_left_c + j]
                )

            grades += acis_rubric[3 * i + j] * is_pass_th2
            sum += subtracted[frame_idx, top_left_r + i, top_left_c + j] * is_pass_th2

    evtlist = np.empty(
        (frame_idx.shape[0],),
        dtype=FIELD_NAMES,
    )

    evtlist["X"] = row_idx
    evtlist["Y"] = column_idx
    evtlist["ISLAND"] = islands
    evtlist["GRADE_ACIS"] = grades
    evtlist["SUM"] = sum

    return evtlist


def plot_spectra(eventlist, bin_size=50, yscale="log"):
    plt.figure(figsize=(10, 6))

    bins = 10000 // bin_size
    counts, bins = np.histogram(eventlist["SUM"], bins, range=(0, 10000))
    bins = bins[:-1] + bin_size / 2
    plt.plot(
        bins,
        counts / bin_size,
        color="black",
        label="All Events",
        drawstyle="steps-mid",
    )

    for name, events, color in zip(
        ["Single Pixel Event", "Single Splits", "Single Splits L"],
        [s, ss, ssl],
        ["#1f77b4", "#ff7f0e", "#2ca02c"],
    ):
        events = np.reshape(events, (-1, 1))
        counts, bins = np.histogram(
            eventlist["SUM"][
                np.sum(eventlist["GRADE_ACIS"] == events, axis=0).astype(bool)
            ],
            bins,
            range=(0, 10000),
        )
        bins = bins[:-1] + bin_size / 2
        plt.plot(
            bins, counts / bin_size, color=color, label=name, drawstyle="steps-mid"
        )

    plt.yscale(yscale)
    plt.legend(frameon=False, loc="upper right")

    # plt.xlim(0, 8000)
    plt.grid(alpha=0.35)

    plt.xlabel("eV")
    plt.ylabel(f"Counts / {bin_size} eV")

    return counts, bins


def get_events(
    data_list, gain=1, sigma1=5, sigma2=3, edgecut=3, masky=None, is_local=True
):
    # Get pixel edge cut

    edgepix = np.zeros((550, 550)).astype(bool)

    if edgecut == 0:
        edgepix[:, :] = True
    else:
        edgepix[edgecut:-edgecut, edgecut:-edgecut] = True

    darkstd = 0

    for i in data_list:
        hdf = h5py.File(i)

        for key in list(hdf.keys()):
            if "dark" in key:
                # darkstd += hdf[f'{key}/std'][:] ** 2
                darkstd += np.std(hdf[f"{key}/subtracted"][:], axis=0) ** 2

        hdf.close()

    darkstd = np.sqrt(darkstd)

    if is_local:
        th1 = sigma1 * darkstd / gain
        th2 = sigma2 * darkstd / gain
    else:
        th1 = sigma1 / gain
        th2 = sigma2 / gain

    all_events_dark = []
    all_events_iron = []

    for i in data_list:
        hdf = h5py.File(i)

        for key in list(hdf.keys()):
            subtracted = np.array(hdf[f"{key}/subtracted"][:]) / gain  # type: ignore

            if "dark" in key:
                if masky is None:
                    masky = np.ones((550, 550)).astype(bool) * edgepix

                f_dark, r_dark, c_dark = get_valid_events(subtracted, th1, mask=masky)

                print(f"Found {len(f_dark)} events for {key}")

                if len(f_dark) == 0:
                    continue

                all_events_dark.append(
                    make_eventlist(subtracted, f_dark, r_dark, c_dark, th2)
                )

            elif "Fe55" in key:
                if masky is None:
                    masky = np.ones((550, 550)).astype(bool) * edgepix

                f_iron, r_iron, c_iron = get_valid_events(subtracted, th1, mask=masky)

                print(f"Found {len(f_iron)} events for {key}")

                if len(f_iron) == 0:
                    continue

                all_events_iron.append(
                    make_eventlist(subtracted, f_iron, r_iron, c_iron, th2)
                )

        hdf.close()

    if len(all_events_dark) > 1:
        evt_dark = np.concatenate(all_events_dark, axis=0)
    else:
        evt_dark = all_events_dark[0]

    if len(all_events_iron) > 1:
        evt_iron = np.concatenate(all_events_iron, axis=0)
    else:
        evt_iron = all_events_iron[0]

    return evt_dark, evt_iron, darkstd


def gain_spectra(data_list, edgecut=3, masky=None, sigma1=5, sigma2=3):
    all_events_iron = []

    edgepix = np.zeros((550, 550)).astype(bool)

    if edgecut == 0:
        edgepix[:, :] = True
    else:
        edgepix[edgecut:-edgecut, edgecut:-edgecut] = True

    th1 = sigma1
    th2 = sigma2

    for i in data_list:
        hdf = h5py.File(i)

        for key in list(hdf.keys()):
            if "Fe55" in key:
                subtracted = np.array(hdf[f"{key}/subtracted"][:])  # type: ignore

                if masky is None:
                    masky = np.ones((550, 550)).astype(bool) * edgepix

                f_iron, r_iron, c_iron = get_valid_events(subtracted, th1, mask=masky)

                print(f"Found {len(f_iron)} events for {key}")

                if len(f_iron) == 0:
                    continue

                all_events_iron.append(
                    make_eventlist(subtracted, f_iron, r_iron, c_iron, th2)
                )

    if len(all_events_iron) > 1:
        evt_iron = np.concatenate(all_events_iron, axis=0)
    else:
        evt_iron = all_events_iron[0]

    plot_spectra(evt_iron, bin_size=10)
    plt.xlim(0, 2000)

    return evt_iron


def find_gain(evtlist, peak_range_dn, clump=False):
    bins = 10000 // 25
    bin_size = 25
    events = 0

    counts, bins = np.histogram(
        evtlist["SUM"][np.sum(evtlist["GRADE_ACIS"] == events, axis=0).astype(bool)],
        bins,
        range=peak_range_dn,
    )
    bins = bins[:-1] + bin_size / 2

    G = models.Gaussian1D(1, 550, 1)
    fit = fitting.TRFLSQFitter()
    m = fit(G, bins, counts)

    if clump:
        gain = 1 / (((5900 + 6400) / 2) / m.mean)
    else:
        gain = 1 / (5900 / m.mean)

    return gain
