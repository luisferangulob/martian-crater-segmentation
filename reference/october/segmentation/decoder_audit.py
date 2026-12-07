"""Independent CPU mask decoder for the archived Ultralytics 8.4.158 audit."""

import torch
from torch.nn.functional import interpolate


def decode_for_comparison(prototypes, coefficients, boxes, image_shape, *, upsample=False):
    """Compute coefficient–prototype logits and clip to half-open detection boxes.

    Prototypes have shape (channels, height, width), coefficients have shape
    (detections, channels), and box coordinates are in input-image pixels.
    For the upsampled path, interpolate logits before clipping and thresholding.
    """
    channels, mask_height, mask_width = prototypes.shape
    image_height, image_width = image_shape
    logits = (coefficients @ prototypes.float().reshape(channels, -1)).reshape(
        len(coefficients), mask_height, mask_width)
    bounds = boxes.clone()
    if upsample:
        logits = interpolate(logits[None], image_shape, mode="bilinear", align_corners=False)[0]
    else:
        bounds[:, [0, 2]] *= mask_width / image_width
        bounds[:, [1, 3]] *= mask_height / image_height
    height, width = logits.shape[-2:]
    x = torch.arange(width, device=logits.device)[None, None, :]
    y = torch.arange(height, device=logits.device)[None, :, None]
    return ((logits > 0) & (x >= bounds[:, 0, None, None]) & (x < bounds[:, 2, None, None])
            & (y >= bounds[:, 1, None, None]) & (y < bounds[:, 3, None, None]))
