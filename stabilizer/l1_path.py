"""L1 optimal camera path, after Grundmann, Kwatra, and Essa (CVPR 2011).

The smoothed path is not computed by averaging. It is chosen by solving a
linear program (an optimization whose goal and rules are sums and
differences) that minimizes

    w1 * sum |velocity| + w2 * sum |acceleration| + w3 * sum |jerk|

where velocity, acceleration, and jerk are the first, second, and third
frame-to-frame differences of the path. Because the cost uses absolute values
(the L1 norm), the solution tends to make these differences exactly zero over
long stretches. The path then splits into segments that hold still
(velocity 0), move at constant speed (acceleration 0), or ease in and out
(jerk 0). The solver decides where each segment goes, so the smoothing
adapts to the motion.

Each frame's new position must stay within a margin of the original, so the
correction can be hidden by the shared crop. The paper's default weights
(10, 1, 100) are used without tuning.

Simplifications compared with the paper, also recorded in the report:
- Each of the four similarity parameters is solved as its own 1D problem
  instead of one joint problem over the frame-to-frame update transforms.
- The crop rule bounds each parameter separately instead of constraining the
  four crop-window corners. The shared renderer still enforces the exact
  minimum retained area afterwards.
- A fidelity cost proximity * sum |new - original| is added, as in L1 trend
  filtering. Without it the paper's cost treats every path inside the crop
  margin as equally good, so on short clips with a 90% crop floor the path
  drifts inside the margin and slows deliberate pans. With proximity = 0 the
  paper's formulation is recovered (plus a tiny tie-break).
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from stabilizer.trajectory import path_parameters, similarity_matrices

PAPER_WEIGHTS = (10.0, 1.0, 100.0)
# Many paths can be equally smooth (any constant is, for a still camera). A tiny
# cost on |new - original| picks the one closest to the original among them.
TIE_BREAK = 1e-3
# Frozen after development-only calibration (scripts/calibrate_classic_smoothers.py,
# docs/classic-smoothers/calibration.json). The paper's weights are kept; only the
# fidelity weight was chosen. Rotation and scale get a quarter of the crop margin,
# set beforehand because no development case contains roll or zoom.
L1_PROXIMITY = 5.0
L1_ROTATION_SHARE = 0.25


def _difference_matrix(count, order):
    """Sparse matrix D so that D @ p gives the order-th differences of p."""
    matrix = sparse.identity(count, format="csr")
    for _ in range(order):
        rows = matrix.shape[0]
        step = sparse.diags([-np.ones(rows - 1), np.ones(rows - 1)], [0, 1], shape=(rows - 1, rows))
        matrix = step @ matrix
    return matrix.tocsr()


def l1_smooth_series(values, bound, weights=PAPER_WEIGHTS, proximity=0.0):
    """Return the L1-optimal series that stays within +/- bound of values.

    Variables are the new path p (n values), one non-negative helper per
    difference, e_k >= |D_k p|, and one per frame, d >= |p - values|.
    Minimizing sum(w_k * e_k) + proximity * sum(d) then minimizes the weighted
    absolute differences while staying linear. proximity = 0 is the paper's
    formulation; a positive value adds a fidelity cost, as in L1 trend
    filtering, so the path cannot drift freely inside the crop margin.
    """
    values = np.asarray(values, dtype=float)
    count = len(values)
    if count < 4:
        return values.copy()

    differences = [_difference_matrix(count, order) for order in (1, 2, 3)]
    sizes = [matrix.shape[0] for matrix in differences]
    helpers = sum(sizes)
    total = count + helpers + count

    # Goal: zero cost on p itself, weight w_k on each difference helper,
    # and the tiny proximity weight on each distance helper d.
    cost = np.concatenate([np.zeros(count)]
                          + [np.full(size, weight) for size, weight in zip(sizes, weights)]
                          + [np.full(count, max(proximity, TIE_BREAK * max(weights)))])

    # Rules: D_k p - e_k <= 0 and -D_k p - e_k <= 0, i.e. |D_k p| <= e_k.
    blocks, limits_right, offset = [], [], count
    for matrix, size in zip(differences, sizes):
        pick = sparse.csr_matrix((np.ones(size), (np.arange(size), offset + np.arange(size))), shape=(size, total))
        padded = sparse.hstack([matrix, sparse.csr_matrix((size, total - count))])
        blocks += [padded - pick, -padded - pick]
        limits_right += [np.zeros(size), np.zeros(size)]
        offset += size
    # Distance rules: p - d <= values and -p - d <= -values, i.e. |p - values| <= d.
    eye = sparse.identity(count, format="csr")
    distance = sparse.hstack([sparse.csr_matrix((count, count + helpers)), eye])
    position = sparse.hstack([eye, sparse.csr_matrix((count, total - count))])
    blocks += [position - distance, -position - distance]
    limits_right += [values, -values]
    rules = sparse.vstack(blocks).tocsr()

    limits = [(value - bound, value + bound) for value in values] + [(0, None)] * (helpers + count)
    result = linprog(cost, A_ub=rules, b_ub=np.concatenate(limits_right), bounds=limits, method="highs")
    if not result.success:
        raise RuntimeError(f"L1 path optimization failed: {result.message}")
    return result.x[:count]


def center_parameters(path, frame_size):
    """Path parameters measured at the frame center instead of the top-left corner.

    Returns (center shift x, center shift y, angle, log scale). A shift of the
    center is what the viewer sees as the picture moving, so the crop margin in
    pixels applies to it directly.
    """
    width, height = frame_size
    center = np.array([(width - 1) / 2, (height - 1) / 2, 1.0])
    parameters = path_parameters(path)
    moved = path @ center
    parameters[:, 0] = moved[:, 0] - center[0]
    parameters[:, 1] = moved[:, 1] - center[1]
    return parameters


def from_center_parameters(parameters, frame_size):
    """Rebuild first-to-current transforms from center-based parameters."""
    width, height = frame_size
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    about_origin = parameters.copy()
    about_origin[:, :2] = 0
    matrices = similarity_matrices(about_origin)
    matrices[:, :2, 2] = center + parameters[:, :2] - matrices[:, :2, :2] @ center
    return matrices


def crop_bounds(frame_size, minimum_area, rotation_share):
    """Per-parameter limits that keep a centered crop of minimum_area plausible.

    The crop keeps sqrt(minimum_area) of each side, leaving a margin of
    (1 - sqrt(minimum_area)) / 2 per side. rotation_share of that margin is
    given to rotation and scale (measured at the frame corner), the rest to
    the shift.
    """
    width, height = frame_size
    side = np.sqrt(minimum_area)
    margin_x, margin_y = (1 - side) / 2 * width, (1 - side) / 2 * height
    half_diagonal = np.hypot(width, height) / 2
    corner_budget = rotation_share * min(margin_x, margin_y)
    return np.array([
        (1 - rotation_share) * margin_x,
        (1 - rotation_share) * margin_y,
        corner_budget / half_diagonal,   # radians: a corner moves about r * angle
        corner_budget / half_diagonal,   # log scale: a corner moves about r * log(s)
    ])


def smooth_l1(path, frame_size, minimum_area=0.90, rotation_share=L1_ROTATION_SHARE, weights=PAPER_WEIGHTS,
              proximity=L1_PROXIMITY):
    """L1-optimal similarity path within the crop margin."""
    parameters = center_parameters(path, frame_size)
    bounds = crop_bounds(frame_size, minimum_area, rotation_share)
    smoothed = np.column_stack([
        l1_smooth_series(parameters[:, column], bounds[column], weights, proximity) if bounds[column] > 0
        else parameters[:, column]
        for column in range(parameters.shape[1])
    ])
    return from_center_parameters(smoothed, frame_size)


# ---------------------------------------------------------------------------
# Joint L1 with the paper's crop-corner (inclusion) rule, and the Kalman -> L1 hybrid
# ---------------------------------------------------------------------------
# Frozen after development-only calibration on 19 cases
# (scripts/calibrate_hybrid.py, docs/hybrid/calibration.json).
L1_CORNER_PROXIMITY = 5.0
HYBRID_PROCESS_NOISE = 250.0
HYBRID_PROXIMITY = 3.0
CORNER_SAFETY_PX = 0.25
# Largest zoom a corrected frame may have relative to the original frame. The
# corner rule alone also accepts zooming in, which buys translation room by
# cutting far more than the crop allows (up to 20% on NUS running clips).
L1_MAX_CORRECTION_ZOOM = 0.02


def _pixel_parameters(path, frame_size):
    """Center parameters with angle and log scale converted to pixels moved at the
    half diagonal, so all four parameters share one unit in the joint cost."""
    radius = np.hypot(*frame_size) / 2
    parameters = center_parameters(path, frame_size)
    parameters[:, 2:] *= radius
    return parameters, radius


def corner_jacobians(path, frame_size, minimum_area=0.90, step=1e-3):
    """Crop corners and how they move in the source frame when the new path changes.

    The renderer keeps a fixed centered crop. Each crop corner c is read from the
    source frame at P S^-1 c, where P is the original path and S the new one. At
    S = P that point is c itself. The returned (frames, 8, 4) array is the
    derivative of the eight corner coordinates (x0..x3, y0..y3) with respect to
    the new path's pixel parameters, found by finite differences per frame.
    """
    from stabilizer.render import _center_crop

    width, height = frame_size
    left, top, right, bottom = _center_crop(width, height, np.sqrt(minimum_area))
    corners = np.array([[left, right - 1, right - 1, left], [top, top, bottom - 1, bottom - 1], [1, 1, 1, 1.0]])
    base, radius = _pixel_parameters(path, frame_size)
    jacobian = np.zeros((len(path), 8, 4))
    for column in range(4):
        moved = base.copy()
        moved[:, column] += step
        moved[:, 2:] /= radius
        sources = (path @ np.linalg.inv(from_center_parameters(moved, frame_size)) @ corners)[:, :2, :]
        jacobian[:, :, column] = (sources.reshape(len(path), 8) - corners[:2].reshape(8)) / step
    return corners[:2].reshape(8), jacobian


def smooth_l1_corners(path, frame_size, proximity=L1_CORNER_PROXIMITY, *, target=None, weights=PAPER_WEIGHTS,
                      minimum_area=0.90, safety=CORNER_SAFETY_PX, max_zoom=L1_MAX_CORRECTION_ZOOM):
    """L1-optimal path solved jointly for all four parameters under the crop-corner rule.

    Cost: sum over parameters of w1|velocity| + w2|acceleration| + w3|jerk|, plus
    proximity * |new - target|. The target is the original path unless another
    path is given (the hybrid passes a Kalman-smoothed path). Rule: every crop
    corner, read back from the source frame, stays inside it, with the corner
    motion linearized around the original path. Unlike `smooth_l1`, the margin is
    not split between shift and rotation beforehand; the solver decides. The
    correction's zoom stays within `max_zoom` (None removes the bound), so the
    solver cannot zoom in to make the corners fit.
    """
    width, height = frame_size
    count = len(path)
    corners, jacobian = corner_jacobians(path, frame_size, minimum_area)
    original, radius = _pixel_parameters(path, frame_size)
    goal = original if target is None else _pixel_parameters(target, frame_size)[0]

    differences = [_difference_matrix(count, order) for order in (1, 2, 3)]
    sizes = [matrix.shape[0] for matrix in differences]
    positions = 4 * count                       # p, parameter after parameter
    helpers = 4 * sum(sizes)                    # e >= |D p| for each parameter and order
    total = positions + helpers + positions     # d >= |p - goal|
    cost = np.concatenate([np.zeros(positions)]
                          + [np.full(size, weight) for _ in range(4) for size, weight in zip(sizes, weights)]
                          + [np.full(positions, max(proximity, TIE_BREAK * max(weights)))])

    def columns(start, size):
        return sparse.csr_matrix((np.ones(size), (np.arange(size), start + np.arange(size))), shape=(size, total))

    blocks, limits_right, offset = [], [], positions
    for parameter in range(4):
        select = columns(parameter * count, count)
        for matrix, size in zip(differences, sizes):
            helper = columns(offset, size)
            blocks += [matrix @ select - helper, -(matrix @ select) - helper]
            limits_right += [np.zeros(size), np.zeros(size)]
            offset += size
        distance = columns(positions + helpers + parameter * count, count)
        blocks += [select - distance, -select - distance]
        limits_right += [goal[:, parameter], -goal[:, parameter]]

    # Corner rule: low <= corner + J (p - original) <= high for each frame and coordinate.
    rows = np.repeat(np.arange(8 * count), 4)
    cols = (np.arange(4)[None, None, :] * count + np.arange(count)[:, None, None]).repeat(8, axis=1).ravel()
    corner_rule = sparse.csr_matrix((jacobian.ravel(), (rows, cols)), shape=(8 * count, total))
    low = np.r_[np.zeros(8)] + safety
    high = np.r_[np.full(4, width - 1.0), np.full(4, height - 1.0)] - safety
    known = np.einsum("tqj,tj->tq", jacobian, original).ravel() - np.tile(corners, count)
    blocks += [corner_rule, -corner_rule]
    limits_right += [np.tile(high, count) + known, -(np.tile(low, count) + known)]

    bounds = [(None, None)] * positions + [(0, None)] * (helpers + positions)
    if max_zoom is not None:
        # Similarity corrections S P^-1 have log scale = log scale(S) - log scale(P).
        reach = np.log1p(max_zoom) * radius
        bounds[3 * count:4 * count] = [(value - reach, value + reach) for value in original[:, 3]]
    result = linprog(cost, A_ub=sparse.vstack(blocks).tocsr(), b_ub=np.concatenate(limits_right),
                     bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Corner-constrained L1 optimization failed: {result.message}")
    smoothed = result.x[:positions].reshape(4, count).T
    smoothed[:, 2:] /= radius
    return from_center_parameters(smoothed, frame_size)


def smooth_kalman_l1(path, frame_size, fps, process_noise=HYBRID_PROCESS_NOISE, proximity=HYBRID_PROXIMITY, **options):
    """Hybrid: a light Kalman (RTS) pass removes fast shake, then corner-constrained L1
    splits the motion into still, constant-speed, and ease pieces that stay close to
    the Kalman path. The crop rule is still applied around the original path."""
    from stabilizer.classic_smoothers import smooth_kalman

    return smooth_l1_corners(path, frame_size, proximity, target=smooth_kalman(path, process_noise, fps), **options)
