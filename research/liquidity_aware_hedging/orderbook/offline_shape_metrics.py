"""Pure book-shape calculations extracted from the original daily report worker."""

import math

from .book_shape import spatial_statistics
from .descriptive import _levels, side_shape


def shape_metrics(book, levels):
    bids, asks = _levels(book.bids), _levels(book.asks)
    if min(len(bids), len(asks)) < levels:
        return None
    bids, asks = bids[:levels], asks[:levels]
    midpoint = (bids[0][0] + asks[0][0]) / 2
    b, bd, bw = spatial_statistics(bids, midpoint, True, 5.)
    a, ad, aw = spatial_statistics(asks, midpoint, False, 5.)
    result = {'midpoint': midpoint, 'spread_bps': (asks[0][0] - bids[0][0]) / midpoint * 10000,
              'tightness_bps': (b['mean_distance_bps'] + a['mean_distance_bps']) / 2,
              'depth_imbalance': (b['depth'] - a['depth']) / (b['depth'] + a['depth']),
              'visible_depth': b['depth'] + a['depth']}
    for side, levels, values, distances, weights in (('bid', bids, b, bd, bw), ('ask', asks, a, ad, aw)):
        result.update({side + '_' + k: v for k, v in values.items()})
        result[side + '_level_count'] = len(levels)
        result[side + '_slope_bps_per_1000'] = side_shape(levels, midpoint, side == 'bid')['slope']
        result.update({side + '_' + k: v for k, v in linear_curve(distances, weights).items()})
    return result


def linear_curve(distances, weights):
    """OLS against cumulative size fraction, matching the live panel's condition."""
    cumulative = []
    total = 0.
    for value in weights:
        total += float(value); cumulative.append(total)
    distances = [float(d) for d in distances]
    n = len(cumulative)
    mx, my = sum(cumulative)/n, sum(distances)/n
    xx = sum((x-mx)**2 for x in cumulative)
    if math.sqrt(xx/n) <= 1e-10:
        return {'linear_slope_bps': None, 'linear_r2': None, 'linear_rmse_bps': None}
    slope = sum((x-mx)*(y-my) for x, y in zip(cumulative, distances))/xx
    intercept = my-slope*mx
    sse = sum((y-intercept-slope*x)**2 for x, y in zip(cumulative, distances))
    sst = sum((y-my)**2 for y in distances)
    return {'linear_slope_bps': slope, 'linear_r2': 1-sse/sst if sst > 0 else None,
            'linear_rmse_bps': math.sqrt(sse/n)}
