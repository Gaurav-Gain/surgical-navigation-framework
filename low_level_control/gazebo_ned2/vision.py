class AreaCalibrator:
    def __init__(self):
        self._samples = []
        self.area_min = None
        self.area_max = None
        self._frozen  = False

    def update(self, area):
        if self._frozen:
            return
        self._samples.append(area)
        s = sorted(self._samples)
        n = len(s)
        self.area_min = s[max(0, int(n * 0.05))] * 0.90
        self.area_max = s[min(n - 1, int(n * 0.95))] * 1.10

    def freeze(self):
        if not self._frozen:
            self._frozen = True
            print(f"[CALIB] Calibrator frozen.  "
                  f"area_min={self.area_min:.0f}  area_max={self.area_max:.0f}")

    def ready(self):
        return self.area_min is not None and self.area_max != self.area_min

    def get(self):
        return self.area_min, self.area_max

    def median(self):
        if not self._samples:
            return None
        s = sorted(self._samples)
        return s[len(s) // 2]