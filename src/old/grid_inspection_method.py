import numpy as np
from astropy.io import fits
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import random
import src.rtn_analysis.estimators as est

## General functions


def z_scores(darks_subbed, darks_robust_std, abs_val=True):
    """Finds the z-score using subtracted dark images (must be subtracted before use)
    and the robust standard deviation found from those subtracted dark images.
    """

    if abs_val:
        return np.abs(darks_subbed / darks_robust_std)
    return darks_subbed / darks_robust_std


def rms(matrix, axis):
    """Finds the rms of a matrix along any axis"""

    return np.sqrt(np.mean(matrix**2, axis=axis))


## Edgecut Mask, rms Cut Mask, RTN/Noise Mask


def edge_mask(frames, edgecut=15):
    edge = np.zeros((frames.shape[1], frames.shape[2]))
    edge[
        0 + edgecut : frames.shape[1] - edgecut, 0 + edgecut : frames.shape[2] - edgecut
    ] = 1

    return edge


def rmscut_mask(pixel_rms, rms_cut):
    return (pixel_rms <= rms_cut).astype(int)


def noise_mask(z, a, f, savename=None):
    a = np.array(a)
    f = np.array(f)

    if a.shape[0] != len(f):
        raise ValueError("Each amplitude range needs to have a corresponding frequency")

    flagged_rtn = 0

    for i in range(len(f)):
        a1 = a[i]

        if a1[1] < 0:
            a1[1] = 1e6

        amp_range = np.sum((z >= a1[0]) & (z < a1[1]), axis=0)
        flagged_rtn += amp_range >= f[i]

    print(f"{np.round(np.mean(flagged_rtn) * 100, 2)}% pixels removed")

    # if not savename is None: np.save(f'masks/{savename}',(~flagged_rtn).astype(int))
    if not savename is None:
        fits.writeto(f"{savename}.fits", (~flagged_rtn).astype(int), overwrite=True)

    return (~flagged_rtn).astype(int)


## Inspecting RTN


# Make the masks for each of the cases provided
def grid_inspection(z, a, f):
    a = np.append(a, -1)
    a = np.array((a[:-1], a[1:])).T
    a = list(map(np.array, a))

    print(f"Performing process with {len(a) * len(f)} tasks")

    task = [delayed(noise_mask)(z, [A], [int(F)]) for A in a for F in f]

    badmasks = Parallel(n_jobs=10, verbose=30)(task)

    return badmasks


# Plot each of the masked pixel distributions to observe when the peak is taken out
def plot_grid_inspection(
    frames,
    masks,
    amplitude,
    frequency,
    rms_cut=1e6,
    edgecut=0,
    rms_cutoff=None,
    x_range=(0, 200),
    mask=False,
):
    # Full frame RMS
    full_rms = rms(frames, axis=0)

    # Masks
    rmscut = rmscut_mask(full_rms, rms_cut)
    edge = edge_mask(frames, edgecut)

    # Pixel Masks
    init_pix = full_rms * rmscut * edge

    da, df = len(amplitude), len(frequency)

    # Plot Stuff
    fig = plt.figure(figsize=(20, da * 2.5))
    gs = gridspec.GridSpec(da, df)

    rms_cutoff = rms_cutoff or np.median(full_rms)
    col = "deeppink" if mask else "aquamarine"

    for i in range(da):
        for j in range(df):
            ax1 = fig.add_subplot(gs[i, j])

            noise = masks[i * df + j] if mask else ~(masks[i * df + j].astype(bool))

            fin_pix = init_pix * noise

            ax1.hist(
                init_pix.flatten(), range=(0.5, x_range[1]), bins=200, color="darkgray"
            )
            ax1.hist(
                fin_pix.flatten(),
                range=(0.5, x_range[1]),
                bins=200,
                alpha=0.5,
                color=col,
            )

            if i == 0:
                ax1.set_title(f"{np.round(frequency[j],2)} >")
            if j == 0:
                if i == (da - 1):
                    ax1.set_ylabel(f"{np.round(amplitude[i],2)} >")
                else:
                    ax1.set_ylabel(
                        f"{np.round(amplitude[i],2)} - {np.round(amplitude[i+1],2)}"
                    )

            ax1.text(
                0.5,
                0.9,
                f"{np.round(np.mean(noise)*100,2)}% masked",
                transform=ax1.transAxes,
                ha="center",
                va="top",
            )
            ax1.set_yscale("log")
            ax1.set_xlim(x_range[0], x_range[1])
            ax1.axvline(rms_cutoff, color="green", alpha=0.5)
            ax1.margins(0.15)


def plot_rms(frames, badpixmask, rms_cut=None, edgecut=0):
    rms_cut = rms_cut or 1000

    # Full frame RMS
    full_rms = rms(frames, axis=0)

    # Masks
    rmscut = rmscut_mask(full_rms, rms_cut)
    edge = edge_mask(frames, edgecut)
    noise = badpixmask

    # Pixel Masks
    init_pix = full_rms * edge
    fin_pix = init_pix * noise * rmscut

    print(f"{np.nanmedian(init_pix)=}")
    print(f"{np.nanmedian(fin_pix)=}")
    print(f"{np.nanmean(init_pix)=}")
    print(f"{np.nanmean(fin_pix)=}")

    plt.hist(init_pix.flatten(), range=(3, 20), bins=1000, color="gray")
    plt.hist(fin_pix.flatten(), range=(3, 20), bins=1000, alpha=0.5, color="aquamarine")
    plt.yscale("log")


def find_remains(fin_pix, z, frames, rms_cut=0, n_count=10):
    idxs = np.array(np.where((fin_pix > rms_cut))).T

    if len(idxs) < n_count:
        n_count = len(idxs)

    print(f"{len(idxs)} RTN pixels not found, here's {n_count}:")

    for i in range(n_count):
        if len(idxs) < n_count:
            pix_idx = idxs
        else:
            pix_idx = random.choice(idxs)
        print(pix_idx)

        plt.figure(figsize=(16, 4))
        # fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

        plt.subplot(131)
        plt.hist(z[:, pix_idx[0], pix_idx[1]], bins=100)
        plt.title("z-score histogram")

        plt.subplot(132)
        plt.hist(frames[:, pix_idx[0], pix_idx[1]], bins=100)
        plt.title("pixel histogram")

        plt.subplot(133)
        plt.scatter(np.arange(5000), frames[:, pix_idx[0], pix_idx[1]], s=1)
        plt.title("pixel scatter")

        plt.show()

    return idxs


def plot_remains(idxs, sample, z_score, n_samp=1):
    for i in range(n_samp):
        x, y = random.choice(idxs)
        # x, y = 0,0
        print(f"({x=}, {y=})")
        # x, y = np.random.randint(0, 550, 2)
        # x, y = random.choice(idx[(r > 250) & (rms < 10)])
        # x, y = random.choice(speedster_det3)
        xarr = np.linspace(-100, 100, 800)
        px_data = sample[:, x, y].reshape(1, 1, -1)

        print(f"{np.sum(z_score[:, x, y] > 5, axis=0)=}")

        cutoff = 2

        shading = est.is_not_outlier(np.asarray(px_data), cutoff)

        def normal(mu, sigma):
            return lambda x: (
                1
                / (np.sqrt(2 * np.pi) * sigma)
                * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
            )

        omean, ostd = np.nanmean(px_data), np.nanstd(px_data)
        print(f"{omean=}, {ostd=}")
        rmean, rstd = (
            est.robust_mean(np.asarray(px_data * shading)).squeeze(),
            est.trimmed_mad(np.asarray(px_data * shading), 0.2).squeeze(),
        )
        print(f"{rmean=}, {rstd=}")

        madstd = est.median_absolute_deviation(np.asarray(px_data)).squeeze()
        print(f"{madstd=}")

        # rms = full_rms[x, y]
        # print(f"{rms=}")

        shading[np.isnan(shading)] = -1

        px_data = px_data.flatten()
        plt.figure(figsize=(15, 10))

        plt.subplot(221)
        plt.scatter(
            np.arange(px_data.shape[-1]),
            px_data,
            marker="s",
            s=1,
            c=shading,
            cmap="rainbow",
        )
        # plt.ylim(-0.1, 0.1)
        plt.xlabel("Frame Idx")
        plt.ylabel("Mean Centered ADU")

        plt.subplot(222)
        plt.hist(px_data, bins=40, range=(-100, 100))
        plt.xlabel("Mean Centered ADU")
        plt.ylabel("Counts")

        plt.subplot(223)
        plt.hist(px_data, bins=40, range=(-100, 100), density=True, alpha=0.4)
        plt.plot(xarr, normal(omean, ostd)(xarr), label="Normal estimate")
        plt.plot(xarr, normal(rmean, madstd)(xarr), label="MAD")
        plt.plot(xarr, normal(rmean, rstd)(xarr), label="Trimmed MAD")
        plt.xlabel("Mean Centered ADU")
        plt.ylabel("PMF")
        plt.legend(frameon=False)

        plt.subplot(224)
        plt.hist(
            (px_data - omean) / ostd,
            bins=100,
            range=(-10, 10),
            alpha=0.4,
            label="Normal estimate",
        )
        plt.hist(
            (px_data - rmean) / madstd,
            bins=100,
            range=(-10, 10),
            alpha=0.4,
            label="MAD",
        )
        plt.hist(
            (px_data - rmean) / rstd,
            bins=100,
            range=(-10, 10),
            alpha=0.4,
            label="Trimmed MAD",
        )
        plt.xlabel("Z-Score")
        plt.ylabel("Count")
        plt.legend(frameon=False)

        plt.show()
