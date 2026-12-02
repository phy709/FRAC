import numpy as np

def bbox_from_mask(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('Mask must be HxW')
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

def square_crop_box(mask, min_side: int, context: float = 2.0):
    "Square source-image ROI centered on predicted mask, always in-bounds."
    h, w = np.asarray(mask).shape
    if h < 1 or w < 1:
        raise ValueError('Invalid image size')
    bb = bbox_from_mask(mask)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    side = min(min(h, w), max(int(min_side), int(np.ceil(context * max(x1-x0, y1-y0)))))
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    sx = int(np.clip(np.rint(cx - side/2), 0, w-side))
    sy = int(np.clip(np.rint(cy - side/2), 0, h-side))
    return sx, sy, sx + side, sy + side
