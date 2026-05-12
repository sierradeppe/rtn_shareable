import h5py
import hdf5plugin
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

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


def get_events(
    data_list,
    std_map,
    source,
    sigma1,
    sigma2,
    gain=1,
    edgecut=3,
    is_local=True,
    masky=None,
):
    """Inputs:
    data_list - list of hdf5 files to get events from each of these files
    darkstd - standard deviation map of the detector (in DN)
    source - Fe55 or Dark
    sigma1 - global threshold 1 for is_local == False or local threshold 1 std for is_local == True
    sigma2 - global threshold 2 for is_local == False or local threshold 2 std for is_local == True
    gain - single gain or gain map for detector
    edgecut - edge pixels to remove
    is_local - if you are using local or global thresholding
    """
    edgepix = np.zeros((550, 550)).astype(bool)

    if masky is None:
        # Take out edge pixels
        edgepix[edgecut:-edgecut, edgecut:-edgecut] = True




    else:
        edgecut = 1

        edgepix[edgecut:-edgecut, edgecut:-edgecut] = True
        edgepix = edgepix & masky

    std_map = 1 if not is_local else (std_map / gain)

    th1 = sigma1 * std_map
    th2 = sigma2 * std_map


    all_events = []

    # Get eventlist for each data file provided
    for file in data_list:
        # Open h5py file
        with h5py.File(file) as hdf:
            # Find eventlist for each key
            for key in list(hdf.keys()):

                if source in key:

                    srcsub = np.array(hdf[f"{key}/subtracted"][:]) / gain  # type: ignore

                    f, r, c = get_valid_events(srcsub, th1, mask=edgepix)

                    print(f"Found {len(f)} events for {key}")

                    if len(f) == 0:
                        continue

                    all_events.append(make_eventlist(srcsub, f, r, c, th2))

    if len(all_events) > 1:
        evts = np.concatenate(all_events, axis=0)
    else:
        evts = all_events[0]

    return evts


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


def plot_spectra(eventlist, bin_size=50, yscale="log",label=None):
    # plt.figure(figsize=(10, 6))

    bins = 10000 // bin_size
    counts, bins = np.histogram(eventlist["SUM"], bins, range=(0, 10000))
    bins = bins[:-1] + bin_size / 2
    plt.plot(
        bins,
        counts / bin_size,
        # color="black",
        label=label if label is not None else "All Events",
        drawstyle="steps-mid",
    )

    # for name, events, color in zip(
    #     ["Single Pixel Event", "Single Splits", "Single Splits L"],
    #     [s, ss, ssl],
    #     ["#1f77b4", "#ff7f0e", "#2ca02c"],
    # ):
    #     events = np.reshape(events, (-1, 1))
    #     counts, bins = np.histogram(
    #         eventlist["SUM"][
    #             np.sum(eventlist["GRADE_ACIS"] == events, axis=0).astype(bool)
    #         ],
    #         bins,
    #         range=(0, 10000),
    #     )
    #     bins = bins[:-1] + bin_size / 2
    #     plt.plot(
    #         bins, counts / bin_size, color=color, label=name, drawstyle="steps-mid"
    #     )

    plt.yscale(yscale)
    plt.legend(frameon=False, loc="upper right",fontsize=12)

    # plt.xlim(0, 8000)
    plt.grid(alpha=0.35)

    plt.xlabel("eV")
    plt.ylabel(f"Counts / {bin_size} eV")

    return counts, bins


def getgain(eventlist, peak_range_dn, bin_size, level=0.8, events=0):
    bins = int(np.abs(np.diff(peak_range_dn)) // bin_size)

    counts, bins = np.histogram(
        eventlist["SUM"][eventlist["GRADE_ACIS"] == 0],
        bins,
        range=peak_range_dn,
    )

    bins = bins[:-1] + bin_size / 2

    a, m, s = gaussianFit(counts, bins, plot=True, level=level)

    gain = 1 / (5900 / m)

    return gain


def gaussianFit(counts, bin_centers, plot=False, level=0.8):
    """Fairly robust gaussian fit, requires peak to be maximum value; level defines what is included in the gaussian fit"""

    assert (
        level <= 1
    ), "level defines inclusion of bins based on amplitude relative to the peak, value must be less than one"
    ind_max = np.argmax(counts)
    threshold = np.sum([(1 - level) * np.median(counts), level * counts[ind_max]])
    N = np.argmax(
        (counts[ind_max:] < threshold)
    )  # fit out to full width at quarter max
    included_ind = np.arange(max(0, ind_max - N), min(len(counts) - 1, ind_max + N))

    def gaussian(x, amplitude, mean, std):
        """Calculates the Gaussian distribution."""
        return amplitude * np.exp(-((x - mean) ** 2) / (2 * std**2))

    coeff, var_matrix = curve_fit(
        gaussian,
        bin_centers[included_ind],
        counts[included_ind],
        p0=[np.max(counts), bin_centers[ind_max], bin_centers[ind_max] * 0.01],
        bounds=(0, np.inf),
        sigma=(np.sqrt(counts[included_ind] + 0.75) + 1),
        absolute_sigma=True,
    )

    if plot:
        plt.plot(bin_centers, counts, "ko")
        plt.plot(bin_centers[included_ind], counts[included_ind], "bs")
        plt.plot(
            bin_centers[included_ind],
            gaussian(bin_centers[included_ind], *coeff),
            color="tab:red",
        )
        plt.xlabel("ADU")
        plt.ylabel("Counts")
        plt.show()

    return coeff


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