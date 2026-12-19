"""Small MJCF copies of terrain from the project's ETH Fig. 3 training scene 0.

Source: results/yaoqi/fig3/scenes/0/solids.npz generated with ETH RSL's
leggedrobotics/terrain-generator at 7be9d9a6ebbed7dc669486426184a4694bfd0bb6,
WFC seed 31041. The source indices below are zero-based. Embedding these few
reduced blocks keeps MJCF generation independent of files and network access.
All input coordinates and dimensions are in metres, x and y are lower bounds.
"""
import xml.etree.ElementTree as ET


def _box(body, name, group, x, y, z, w, h, depth, color):
    def vec(*a):
        return ' '.join(f'{v:.14g}' for v in a)

    ET.SubElement(body, 'geom', name=name, group=str(group), type='box',
                  pos=vec(x+w/2, y+h/2, z+depth/2), size=vec(w/2, h/2, depth/2),
                  rgba=vec(*color, 1))


# Perlin fields, rows along +y. Mean of each 10x10 patch of the 100x100
# samples at the lower corners of the source cells, scaled to [0, 1000].
_ROCK = (
    (  # fields[10], perlin_5_rotated_0_180
        ( 32,  97,   0,  79, 138,   1, 186, 388, 252,  58),
        (300, 258,  94, 662, 723,  72, 403, 974, 461,  77),
        (246, 205,  55, 795, 545,  16,  31,  39,   0,   0),
        ( 17,   0,   0, 175, 103,   0,   0, 210,  56,   0),
        (  0,   3,   6,   9,   1,   0,  19, 546, 543,  90),
        (  0, 141, 605, 406, 617, 430,  89,   0,  42, 136),
        (  0, 140, 197, 313, 1000, 642,  44,  40,   0,   1),
        (  1, 144,  52,  36, 193,  27,  62,  83,   1,  42),
        (  3, 316, 536, 480,  19,   2,   4,   0,   0,   1),
        (  0,  33, 145, 189,  60,   0,   0,   0,   0,   0),
    ),
    (  # fields[14], perlin_6_0_180
        ( 33,  59,   0,   0,  41, 115,   1,  34,   1,   0),
        (241, 428,   0,  28, 477,  50,   1,   1,   0,   0),
        (351, 913,  34, 244, 584,   0,  31,  64,   0,   0),
        (255, 488,  34,   6,  42,  55,  43,  86,   3,   0),
        (  2,  55,  15,   0,   0, 381, 537,  29,   1,   0),
        (103, 634, 429,  82,   0, 614, 1000, 190,  13,  40),
        (115, 732, 900, 188,  10, 424, 358,  70, 441, 181),
        (  0, 120,  73,   0,   2, 558, 202,  29, 539, 140),
        ( 66, 204, 164,   0,   8, 213, 172, 168, 344,  38),
        ( 52, 354, 273,  16,   0,   0,   0,  10,   6,   0),
    ),
    (  # fields[28], perlin_9_5_180
        (  0,   0,   0,   0,   0,   0,   0,   0,   0,   0),
        (  0,   0,   0,   0,   8,   0,   0,   0,   0,   0),
        (  0,  11,  46,  93, 135,  18,  32,  66,  10,  28),
        (  0,   4,  35, 104, 197, 188, 199, 215, 129, 149),
        (  0,   0,  25,  39, 149, 408, 448, 339, 271, 276),
        (  0,   9, 105, 157, 201, 593, 723, 529, 472, 483),
        (  0,  12, 167, 185, 215, 584, 686, 614, 741, 687),
        (  0,   0,  73,  79, 134, 615, 679, 727, 934, 821),
        (  0,   1,  83,  93, 222, 506, 666, 816, 1000, 894),
        (  0,   4,  99, 191, 270, 406, 543, 739, 882, 973),
    ),
    (  # fields[21], perlin_8_rotated_4
        (1000, 758, 574, 513, 385, 326, 224,  86,   1,   0),
        (759, 648, 474, 446, 395, 346, 286, 140,  12,   0),
        (708, 626, 690, 646, 473, 383, 209,  78,   4,   0),
        (545, 495, 527, 587, 614, 534, 247,  91,   5,   0),
        (477, 394, 278, 479, 572, 489, 283, 146,  11,   0),
        (333, 458, 454, 330, 193, 225, 125,  18,   1,   0),
        (143, 162, 253, 118,  36, 140, 152,  16,   0,   0),
        ( 29,  12,  80,  34,  29, 129, 171,  60,   1,   0),
        (  0,   1,  13,   5,   1,  16,  17,   2,   0,   0),
        (  0,   0,   0,   0,   0,   0,   0,   0,   0,   0),
    ),
)

# Upright overhang grids. The first value is the source thickness in metres.
# Each grid holds the original underside offsets in millimetres, rows along +y.
_HANGING = (
    (1.0,  # roofs[1344:1360]
        (516, 598,   0, 573),
        (766, 196, 527, 221),
        (329, 154, 547, 185),
        (186,  36, 287, 250),
    ),
    (1.0,  # roofs[1711:1720]
        (495,   0, 540),
        (143, 430, 435),
        (132, 557, 663),
    ),
    (2.0,  # roofs[3:12]
        (915, 598,  43),
        (854, 638,   0),
        (1050, 452, 150),
    ),
    (1.0,  # roofs[2064:2073]
        ( 59, 347, 924),
        ( 74, 323, 351),
        (115, 111,   0),
    ),
)

# Grounded stair solids as x0, y0, x1, y1, level. Each footprint is on
# the integer source grid after removing the unused border of the ETH tile.
_STEPS = (
    (11,  # boxes[76:85], stair_wall_()_9_y_180
        (  0,   0,  11,   2,   1),
        (  0,   2,   2,  11,   1),
        (  2,   2,  11,   4,   2),
        (  2,   4,   4,  11,   2),
        (  4,   4,  11,   6,   3),
        (  4,   6,   6,  11,   3),
        (  6,   6,  11,   8,   4),
        (  6,   8,   8,  11,   4),
        (  8,   8,  11,  11,   5),
    ),
    (11,  # boxes[128:137], stair_wall_()_10_90
        (  0,   0,   3,   3,   5),
        (  0,   3,   5,   5,   4),
        (  0,   5,   7,   7,   3),
        (  0,   7,   9,   9,   2),
        (  0,   9,  11,  11,   1),
        (  3,   0,   5,   3,   4),
        (  5,   0,   7,   5,   3),
        (  7,   0,   9,   7,   2),
        (  9,   0,  11,   9,   1),
    ),
    (6,  # boxes[259:264], stair_wall_()_0_x_270
        (  0,   0,   6,   1,   1),
        (  0,   1,   6,   2,   2),
        (  0,   2,   6,   3,   3),
        (  0,   3,   6,   4,   4),
        (  0,   4,   6,   6,   5),
    ),
    (11,  # boxes[27:36], stair_offset_wall_()_10_x_270
        (  0,   0,   2,   9,   1),
        (  0,   9,  11,  11,   1),
        (  2,   0,   4,   7,   2),
        (  2,   7,  11,   9,   2),
        (  4,   0,   6,   5,   3),
        (  4,   5,  11,   7,   3),
        (  6,   0,   8,   3,   4),
        (  6,   3,  11,   5,   4),
        (  8,   0,  11,   3,   5),
    ),
)


def add_rock(body, name, x, y, w, h, base, relief, *, index=0):
    """Add ground columns up to base + relief. Zero cells expose the floor."""
    grid = _ROCK[index % len(_ROCK)]
    dx, dy = w/len(grid[0]), h/len(grid)
    for j, row in enumerate(grid):
        for i, value in enumerate(row):
            if not value:
                continue
            t = value/1000
            color = (.59+.17*t, .62+.15*t, .68+.10*t)
            _box(body, f'{name}_{j}_{i}', 5, x+i*dx, y+j*dy, base,
                 dx, dy, t*relief, color)


def add_hanging(body, name, x, y, w, h, bottom, *, index=0):
    """Place a roof cluster. Preserve relative depths while limiting total height."""
    thickness, *grid = _HANGING[index % len(_HANGING)]
    dx, dy = w/len(grid[0]), h/len(grid)
    span = max(map(max, grid))/1000
    scale = 1.2/(thickness+span)
    for j, row in enumerate(grid):
        for i, mm in enumerate(row):
            t = mm/(span*1000)
            color = (.54+.11*t, .61+.10*t, .72+.07*t)
            _box(body, f'{name}_{j}_{i}', 1, x+i*dx, y+j*dy,
                 bottom+mm*.001*scale, dx, dy, thickness*scale, color)


def add_steps(body, name, x, y, w, h, base, rise, *, index=0):
    """Place a five-level stair obstacle with total vertical rise in metres."""
    units, *blocks = _STEPS[index % len(_STEPS)]
    dx, dy = w/units, h/units
    for j, (x0, y0, x1, y1, level) in enumerate(blocks):
        color = (.68+.025*level, .69+.02*level, .72+.012*level)
        _box(body, f'{name}_{j}', 0, x+x0*dx, y+y0*dy, base,
             (x1-x0)*dx, (y1-y0)*dy, rise*level/5, color)
