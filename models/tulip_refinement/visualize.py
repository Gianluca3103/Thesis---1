"""Comparable range-image and 3D views with shared scales and camera."""

import numpy as np

from .geometry import LIDAR, MEASURED, RADAR, range_image


def save_views(folder, frame, clean, original, refined, provenance, grid, scene_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    folder.mkdir(parents=True, exist_ok=True)
    names = ("Clean LiDAR", "Original reconstruction", "TULIP refinement")
    clouds = (clean, original, refined)
    colors = ("#667788", "#167d4b", "#ba3a72")
    layout = dict(figsize=(16, 5), constrained_layout=True)
    fig, panels = plt.subplots(3, 1, figsize=(15, 6), sharex=True, sharey=True, constrained_layout=True)
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("#141b28")
    for ax, name, xyz in zip(panels, names, clouds):
        image = ax.imshow(range_image(xyz, grid), origin="lower", aspect="auto",
                          vmin=grid.minimum, vmax=grid.maximum, cmap=cmap, interpolation="nearest")
        ax.set_title(name)
        ax.set_ylabel("Beam row")
    panels[-1].set_xlabel("Azimuth column")
    fig.colorbar(image, ax=panels.tolist(), label="Range (m)")
    fig.suptitle(f"{scene_label} {frame}")
    fig.savefig(folder / f"{frame}_range.png", dpi=150)
    plt.close(fig)

    fig, panels = plt.subplots(1, 3, subplot_kw={"projection": "3d"}, **layout)
    extents = np.concatenate(clouds)
    lower, upper = extents.min(0), extents.max(0)
    for axis, name, xyz in zip(panels, names, clouds):
        if name == names[0]:
            axis.scatter(*xyz.T, s=0.15, color=colors[0], depthshade=False)
        else:
            for source, color in zip((MEASURED, LIDAR, RADAR), colors):
                points = xyz[provenance == source]
                axis.scatter(*points.T, s=0.15 if source == MEASURED else 2, color=color, depthshade=False)
        axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title=name)
        axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
        axis.set_box_aspect(np.maximum(upper - lower, 0.1))
        axis.zaxis.set_major_locator(MaxNLocator(4))
        axis.view_init(elev=27, azim=-63)
    fig.legend([Line2D([], [], color=color, marker=".", linestyle="None") for color in colors],
               ["Measured LiDAR", "LiDAR-head return", "Radar-head return"], loc="outside lower center", ncol=3)
    fig.suptitle(f"{scene_label} {frame}")
    fig.savefig(folder / f"{frame}_3d.png", dpi=150)
    plt.close(fig)
