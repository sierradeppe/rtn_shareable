import numpy as np
import src.rtn_analysis.mask as mask
import matplotlib.pyplot as plt
import src.rtn_analysis.estimators as est
from fast_histogram import histogram1d


def z_score(sample):
    sample = sample.swapaxes(0, -1)
    shading = est.is_not_outlier(sample, 2)
    mean, std = (
        np.atleast_3d(est.robust_mean(np.asarray(sample * shading))),
        np.atleast_3d(est.trimmed_mad(np.asarray(sample * shading), 0.2)),
    )

    z = np.abs((sample - mean) / std)

    sample = sample.swapaxes(0, -1)
    return z.swapaxes(0, -1)


def fakeStack(readnoise, A, F, frames, det_size):
    """
    readnoise - list of readnoise values
    A - amplitude of rtn in the stack
    F - frequency of rtn in the stack
    frames - number of frames the stack has
    s1 - frame size x
    s2 - frame size y
    """

    sd = np.random.choice(readnoise, det_size[0] * det_size[1]).reshape(
        det_size[0], det_size[1]
    )
    noisemap = np.random.normal(0, sd, size=(frames, det_size[0], det_size[1]))
    freqmap = np.random.rand(frames, det_size[0], det_size[1])
    RTN_amp = (np.logical_and(freqmap >= F / 2, freqmap < F) * -A) + (
        (freqmap < F / 2) * A
    )
    RTN_map = noisemap + RTN_amp

    return RTN_map


def plot_sims(
    amplitude, frequency, fake_z_nominal, fake_z_test_nominal, readnoise, z_range
):
    # Make a simulated batch of frames with RTN and get their equivalent z scores
    fake = fakeStack(
        readnoise, A=amplitude, F=frequency, frames=5000, det_size=(100, 100)
    )
    fake_z = z_score(fake)

    # Make a simulated batch of frames and get their equivalent z scores
    # This is for testing purposes to test against the previous simulated data
    fake_test = fakeStack(
        readnoise, A=amplitude, F=frequency, frames=5000, det_size=(100, 100)
    )
    fake_z_test = z_score(fake_test)

    # Original Mask cutoffs found from grid searching
    a_mask_og = np.array(
        (
            1.5,
            2,
            2.5,
            3,
            3.5,
            4,
            4.5,
            5,
            5.5,
            6,
            6.5,
            7,
            7.5,
            8,
            8.5,
            9,
            9.5,
            10,
            10.5,
            11,
            11.5,
            12,
            12.5,
            13,
            13.5,
            14,
            14.5,
            15,
            15.5,
        )
    )
    a_mask_og = np.append(a_mask_og, -1)
    a_mask_og = np.array((a_mask_og[:-1], a_mask_og[1:])).T
    a_mask_og = list(map(tuple, a_mask_og))

    f_mask_og = [
        690,
        423,
        241,
        128,
        66,
        38,
        22,
        14,
        10,
        7,
        6,
        5,
        *([4] * 3),
        *([3] * 5),
        *([2] * 8),
        1,
    ]

    # Use the original mask to make a bad pixel mask using both data with RTN and nominal data
    badpixmask_ogmask_rtn = mask.noise_mask(fake_z_test, a_mask_og, f_mask_og)
    badpixmask_ogmask_nominal = mask.noise_mask(
        fake_z_test_nominal, a_mask_og, f_mask_og
    )

    # Find the paramters corresponding to z cutoffs and freq cutoffs
    # z_thresholds = z_score_spec(fake_z,fake_z_nominal,z_range)
    z_thresholds = z_score_spec(fake_z, fake_z_nominal, z_range)

    # Define all parameters from z_score_spec
    z_scores = z_thresholds[0]
    f_scores = z_thresholds[1]
    max_rng = z_thresholds[2]

    tp_mask = np.zeros(len(z_scores))
    fp_mask = np.zeros(len(z_scores))

    # For each z_score, find the percentage of pixels found using the new mask parameters
    for i in range(len(z_scores)):
        # Make new mask cutoffs dependent on the z_score and f_score
        a_mask = np.array((z_scores[i], max_rng))
        # a_mask = np.append(a_mask,-1)
        a_mask = np.array((a_mask[:-1], a_mask[1:])).T
        a_mask = list(map(tuple, a_mask))

        f_mask = [f_scores[i]]

        # Use the new mask to make a bad pixel mask using both data with RTN and nominal data
        badpixmask_rtn = mask.noise_mask(fake_z_test, a_mask, f_mask)
        badpixmask_nominal = mask.noise_mask(fake_z_test_nominal, a_mask, f_mask)

        # Save each percentage as an individual value
        tp_mask[i] = np.sum(~(badpixmask_rtn.astype(bool)))
        fp_mask[i] = np.sum(~(badpixmask_nominal.astype(bool)))

    precision_og = np.sum(~(badpixmask_ogmask_rtn.astype(bool))) / (
        np.sum(~(badpixmask_ogmask_rtn.astype(bool)))
        + np.sum(~(badpixmask_ogmask_nominal.astype(bool)))
    )
    recall_og = np.sum(~(badpixmask_ogmask_rtn.astype(bool))) / (100 * 100)
    f_og = (2 * precision_og * recall_og) / (precision_og + recall_og)

    precision = tp_mask / (tp_mask + fp_mask)
    recall = tp_mask / (100 * 100)
    f = (2 * precision * recall) / (precision + recall)

    # Plot important stuff
    plt.plot(z_scores, f_scores)
    plt.show()

    plt.scatter(precision, recall)
    # plt.hlines(precision_og,min(z_scores),max(z_scores),color='green')
    plt.show()

    plt.plot(z_scores, f)
    plt.hlines(f_og, min(z_scores), max(z_scores), color="green")
    plt.show()

    return precision, recall, f


def z_score_spec(fake_z, fake_z_nominal, z_scores=None):
    # Gets the max from a fake dataset with RTN
    max_rng = np.max(fake_z)

    # Make a histogram of data that is includes no nominal pixels
    n_rtn = histogram1d(fake_z.flatten(), range=(0, max_rng), bins=500)
    n_nom = histogram1d(fake_z_nominal.flatten(), range=(0, max_rng), bins=500)
    sub_counts = n_rtn - n_nom

    n = sub_counts * (sub_counts > 0)
    m = np.linspace(0, max_rng, 500)
    n[m <= 1] = 0

    # If a list of z_scores is not provided, thresholds are set automatically
    if z_scores is None:
        th1 = m[n != 0][0]
        th2 = m[np.where(n == np.max(n))[0][0]]
        thmid = (th1 + th2) / 2
        th3 = (th1 + thmid) / 2
        th4 = th1 - (thmid - th3)
        th5 = th4 - (thmid - th3)

        threshold = np.array((th5, th4, th1, th3, thmid))

    else:
        threshold = z_scores

    print(threshold)

    # Plot what the z score range looks like for nominal and rtn frames
    ##########################################################
    # plt.plot(m,n)

    # for i in range(len(threshold)):
    #     plt.vlines(threshold[i],0,np.max(n),color='green')

    # plt.show()

    # plt.hist(fake_z_nominal.flatten(), range = (0,max_rng), bins=500);
    # plt.hist(fake_z.flatten(),range = (0,max_rng), bins=500, alpha=0.5);

    # for i in range(len(threshold)):
    #     plt.vlines(threshold[i],0,40000,color='green')

    # plt.show()
    ##########################################################

    vlined = np.zeros(len(threshold))

    # Each threshold gets its own frequency cutoff
    for i in range(len(threshold)):
        # This makes sure that the z_range is including all data points starting with the given threshold
        z_range = (threshold[i], max_rng)

        # Get nominal count rates from simulated data and the corresponding histogram values
        count_rates_nominal = np.sum(
            (fake_z_nominal > z_range[0]) & (fake_z_nominal <= z_range[1]), axis=0
        )
        n_nominal = histogram1d(
            count_rates_nominal.flatten(), range=(0, 5000), bins=100
        )
        m_nominal = np.linspace(0, 5000, 100)

        # Get RTN count rates from simulated data and the corresponding histogram values
        count_rates = np.sum((fake_z > z_range[0]) & (fake_z <= z_range[1]), axis=0)
        n = histogram1d(count_rates.flatten(), range=(0, 5000), bins=100)
        m = np.linspace(0, 5000, 100)

        # # This finds the point where both distributions cross
        # vline = find_cross(m_nominal,n_nominal,n)
        # vlined[i] = vline[-1] if len(vline) > 1 else vline

        # This finds the point where the nominal distribution is highest, giving the lowest fp rate
        inter = int((np.where(n_nominal > 0)[0] + 1)[-1])
        # inter = np.percentile(n_nominal,99)
        vlined[i] = m_nominal[inter]

        # Plot both distributions for each z threshold
    ##########################################################
    # plt.plot(m,n)
    # plt.plot(m_nominal,n_nominal)
    # plt.xlabel('count rates')
    # plt.ylabel('number of counts per bin')

    # # for i in range(len(vlined)):
    # #     plt.vlines(vlined[i],0,900,color='green')
    # plt.vlines(vlined[i],0,900,color='green')
    # plt.xlim(0,1000)

    # plt.show()
    ##########################################################

    return threshold, vlined, max_rng


def find_cross(x_axis, nominal, new):
    divide = nominal / new

    entire_list = np.array((x_axis, nominal, new, divide)).T

    entire_list = entire_list[(entire_list[:, 3] >= 0) & (entire_list[:, 3] < np.inf)]

    counts, n_nominal_nan, n_nan, divided_n = (
        entire_list[:, 0],
        entire_list[:, 1],
        entire_list[:, 2],
        entire_list[:, 3],
    )

    idxs = closest_to_one(divided_n)

    x_val = np.zeros(len(idxs))

    if len(idxs[0]) < 2:
        x_val[0] = counts[int(idxs[0][0])]

        return np.array(x_val)

    else:
        for i in range(len(idxs)):
            ys = n_nan[idxs[i]]
            ws = n_nominal_nan[idxs[i]]
            xs = counts[idxs[i]]

            y1, y2 = ys[0], ys[1]
            w1, w2 = ws[0], ws[1]
            x1, x2 = xs[0], xs[1]

            a1 = (w1 - y1) * (x2 - x1)
            a2 = y2 - y1 - w2 + w1

            x_val[i] = (a1 / a2) + x1

        return x_val


def closest_to_one(counts):
    idx = np.linspace(0, len(counts) - 1, len(counts))
    ones = np.zeros(len(counts))

    for i in range(len(counts)):
        ones[i] = np.round(1 - counts[i], 2)
        if ones[i] == 0:
            return np.array([[idx[i]]])

    change = ones[1:] * ones[:-1]

    neg_idx = np.array(np.where(change < 0))

    return np.array((idx[neg_idx], idx[neg_idx + 1])).T.astype(int)[0]
