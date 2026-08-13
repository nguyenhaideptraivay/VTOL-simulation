#!/usr/bin/env python3
"""
Generate a heightmap PNG for the Gazebo world.

Gazebo requires a square image whose side is 2^n + 1 (257 here) in 8-bit
grayscale. The centre is deliberately FLAT and LOW: the UAV starts at 1.5 m
and hovers at 5 m near the origin, so a mountain there would bury it. Relief
rises with radius, giving a ring of hills and peaks around the flight area.
"""

import os

import numpy as np
from PIL import Image

SIDE = 257
FLAT_RADIUS = 0.24      # fraction of half-width kept perfectly flat
RAMP_RADIUS = 0.58      # relief reaches full strength by this radius


def _smooth_noise(rng, side, octaves=5):
    """Sum of upsampled random grids - cheap fractal noise, no dependencies."""
    acc = np.zeros((side, side), dtype=np.float64)
    amp = 1.0
    for o in range(octaves):
        n = max(2, 2**(o+1) + 1)
        coarse = rng.random((n, n))
        img = Image.fromarray((coarse*255).astype(np.uint8)).resize(
            (side, side), Image.BICUBIC)
        acc += amp * (np.asarray(img, dtype=np.float64)/255.0)
        amp *= 0.5
    acc -= acc.min()
    if acc.max() > 0:
        acc /= acc.max()
    return acc


def build_heightmap(seed=7):
    rng = np.random.default_rng(seed)
    ax = np.linspace(-1.0, 1.0, SIDE)
    gx, gy = np.meshgrid(ax, ax)
    r = np.sqrt(gx*gx + gy*gy)

    # 0 inside FLAT_RADIUS, ramping to 1 by RAMP_RADIUS, then held.
    mask = np.clip((r - FLAT_RADIUS) / (RAMP_RADIUS - FLAT_RADIUS), 0.0, 1.0)
    mask = mask*mask*(3 - 2*mask)          # smoothstep

    relief = _smooth_noise(rng, SIDE)
    ridges = np.clip(r - 0.5, 0.0, None)   # extra height far from centre
    height = mask * (0.65*relief + 0.9*ridges/ridges.max())

    height -= height.min()
    if height.max() > 0:
        height /= height.max()
    return (height*255).astype(np.uint8)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, '..', 'ros', 'media')
    out_dir = os.path.abspath(out_dir)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    out = os.path.join(out_dir, 'terrain.png')

    hm = build_heightmap()
    Image.fromarray(hm, mode='L').save(out)

    centre = hm[SIDE//2 - 12:SIDE//2 + 12, SIDE//2 - 12:SIDE//2 + 12]
    print('wrote %s (%dx%d)' % (out, SIDE, SIDE))
    print('centre max level: %d / 255 (must stay near 0 so the flight area is flat)'
          % centre.max())
    print('overall max level: %d / 255' % hm.max())


if __name__ == '__main__':
    main()
