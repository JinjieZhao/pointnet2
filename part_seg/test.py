"""Interactive point viewer. Press t/p to switch between truth and predictions."""

import numpy as np

from .clouds import clouds, parser
from .evaluate_part import from_args


def main():
    args = parser(samples=True, model=True).parse_args()

    from matplotlib import colormaps
    from utils.show3d_balls import showpoints

    palette = colormaps["hsv"](np.arange(50) / 50)[:, :3]
    with from_args(args) as predict:
        for cloud in clouds(args):
            pred = palette[predict(cloud)[0]]
            truth = palette[cloud[:, 6].astype(int)] if cloud.shape[1] == 7 else pred
            showpoints(cloud[:, :3], truth, pred, ballradius=8)


if __name__ == "__main__":
    main()
