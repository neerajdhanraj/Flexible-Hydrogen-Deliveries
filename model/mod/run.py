"""Persistence and historical production forecasts."""

import numpy as np

annual = np.repeat(np.arange(12), np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) * 24)


class Horizon:
    def __init__(self, data, from_year, to_year):
        self.begin = start = (from_year - 1980) * 8760
        stop = (to_year + 1 - 1980) * 8760
        self.n = stop - start
        self.years = np.arange(from_year, to_year + 1, dtype=int)
        self.yearct = len(self.years)
        self.pro = np.ascontiguousarray(data[start:stop], dtype=np.float64)
        self.ptr = np.arange(start - 2, stop)
        self.prev = data[start - 168 : start - 2]
        self.forecast = {
            "persist": np.ascontiguousarray(np.repeat(data[self.ptr - 1, None], 5, axis=1))
        }
        # Exclude production after the last publicly observed value (start-3) for all leads
        ix = np.arange(1, start - 6)
        forecast = self.forecast["persist"].copy()
        for step in range(5):

            def code(i):
                t = i + step
                return (annual[t % 8760] * 24 + t % 24) * 25 + np.minimum(
                    24, (data[i - 1] // 0.5).astype(int)
                )

            groups = code(ix)
            bins = 12 * 24 * 25
            counts = np.bincount(groups, minlength=bins)
            amounts = np.bincount(groups, weights=data[ix + step], minlength=bins)
            targets = code(self.ptr)
            sel = counts[targets] > 0
            forecast[sel, step] = amounts[targets[sel]] / counts[targets[sel]]
        self.forecast["conditional"] = forecast
