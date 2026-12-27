"""Count each tracked object once when its centre crosses a line."""

class LineCounter:
    def __init__(self, position, axis="x", margin=5):
        self.position, self.margin = position, margin
        self.index = 0 if axis == "x" else 1
        self.side = {}       # track id -> -1 or 1
        self.counted = set()
        self.by_class = {}

    def update(self, track_id, box, name):
        centre = (box[self.index] + box[self.index + 2]) / 2
        if abs(centre - self.position) <= self.margin:
            return  # dead zone: stops jitter flipping sides
        side = 1 if centre > self.position else -1
        previous = self.side.get(track_id)
        self.side[track_id] = side
        if previous is not None and previous != side and track_id not in self.counted:
            self.counted.add(track_id)
            self.by_class[name] = self.by_class.get(name, 0) + 1

    @property
    def total(self):
        return len(self.counted)
