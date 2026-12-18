"""Classical decomposition of a monthly time series.

The series is split into three additive parts:
  value = trend + seasonal + residual
Trend comes from a centred 12-month moving average, seasonal
indices are the average detrended value for each calendar
month, and whatever remains is the residual.
"""

import math

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def centred_moving_average(series, period=12):
    """Centred moving average; None where the window does not fit."""
    n = len(series)
    half = period // 2
    trend = [None] * n
    for i in range(half, n - half):
        window = series[i - half:i + half + 1]
        # Endpoints get half weight so the average stays centred.
        total = sum(window) - 0.5 * (window[0] + window[-1])
        trend[i] = total / period
    return trend


def seasonal_indices(series, trend, period=12):
    """Average detrended value for each position in the period."""
    buckets = [[] for _ in range(period)]
    for i, (value, t) in enumerate(zip(series, trend)):
        if t is not None:
            buckets[i % period].append(value - t)
    indices = [sum(b) / len(b) if b else 0.0 for b in buckets]
    # Centre the indices so they sum to zero over a full period.
    mean_index = sum(indices) / period
    return [idx - mean_index for idx in indices]


def decompose(series, period=12):
    """Return dict with trend, seasonal and residual lists."""
    trend = centred_moving_average(series, period)
    indices = seasonal_indices(series, trend, period)
    seasonal = [indices[i % period] for i in range(len(series))]
    residual = [None if t is None else value - t - s
                for value, t, s in zip(series, trend, seasonal)]
    return {"trend": trend, "seasonal": seasonal,
            "residual": residual, "indices": indices}


def residual_stats(residual):
    """Mean, standard deviation and the largest absolute residual."""
    values = [r for r in residual if r is not None]
    mean = sum(values) / len(values)
    variance = sum((r - mean) ** 2 for r in values) / len(values)
    return mean, math.sqrt(variance), max(values, key=abs)


def deseasonalise(series, seasonal):
    """Remove the seasonal component for like-for-like comparison."""
    return [value - s for value, s in zip(series, seasonal)]


def demo_series():
    """Three years of monthly ice-cream sales with summer peaks."""
    seasonal_pattern = [-40, -30, -5, 15, 45, 80, 95, 85, 50, 10, -20, -35]
    series = []
    for month in range(36):
        trend = 200 + month * 3
        wobble = 6 * math.sin(month * 1.7)
        series.append(round(trend + seasonal_pattern[month % 12] + wobble, 1))
    return series


def main():
    series = demo_series()
    parts = decompose(series)
    print("Time Series Seasonality Decomposer")
    print("=" * 40)
    print("Seasonal index by month:")
    for name, index in zip(MONTHS, parts["indices"]):
        bar = "#" * int(abs(index) / 4)
        sign = "+" if index >= 0 else "-"
        print(f"  {name} {index:+7.1f} {sign}{bar}")
    mean, sd, worst = residual_stats(parts["residual"])
    print(f"\nResiduals: mean={mean:+.2f} sd={sd:.2f} largest={worst:+.2f}")
    adjusted = deseasonalise(series, parts["seasonal"])
    print("\nLast 6 months (raw -> deseasonalised):")
    for i in range(len(series) - 6, len(series)):
        print(f"  {MONTHS[i % 12]} raw={series[i]:6.1f} "
              f"adjusted={adjusted[i]:6.1f} trend={parts['trend'][i]}")


if __name__ == "__main__":
    main()
