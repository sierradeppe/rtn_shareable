import glob
import numpy as np
import matplotlib.pyplot as plt
import search


def get_data(specpath):
    data_list = glob.glob(f"{specpath}")
    dark, dark_pdf = search.get_data(data_list)
    return data_list, dark, dark_pdf


def rand_idx_plot(darks,darks_pdf,idxs):
    x = np.linspace(-1024,1024,len(darks_pdf))
    shape1 = darks.shape[1]
    shape2 = darks.shape[2]
    frames = darks.shape[0]

    idx = np.random.choice(idxs[:,0]*shape1 + idxs[:,1])
    idx_x, idx_y = idx // shape1 , idx % shape2

    print(f'{idx_x}, {idx_y}')

    plt.figure(figsize=(6,7))
    plt.scatter(darks[:,idx_x,idx_y], np.linspace(0,frames-1,frames), s = 0.5)
    plt.show()

    plt.hist(darks[:,idx_x,idx_y], bins = len(darks_pdf), range = (-1024,1024))
    plt.plot(np.linspace(-1024,1024, len(darks_pdf)), (darks_pdf*frames) + np.sqrt(darks_pdf*frames) + 2)
    # plt.plot(np.linspace(-1024,1024, len(pdf2)), (pdf2*frames) + np.sqrt(pdf2*frames) + 2)
    plt.xlim(-100,100)
    plt.vlines(-10,0,80, color='orange')
    plt.vlines(10,0,80, color='orange')
    plt.show()
    return