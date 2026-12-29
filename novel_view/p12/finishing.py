from torch.nn import functional as F


def finish(images, source, sharpness, exposure):
    # Bounded local detail change avoids amplifying full-intensity edges.
    if sharpness:
        smooth = F.avg_pool2d(F.pad(images, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        images = images + sharpness * (images - smooth).clamp(-0.12, 0.12)
    if exposure:
        delta = (source.mean((-2, -1), keepdim=True) - images.mean((-2, -1), keepdim=True))
        images = images + exposure * delta.clamp(-0.10, 0.10)
    return images.clamp(0, 1)
