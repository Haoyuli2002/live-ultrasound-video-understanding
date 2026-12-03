"""Sequential PTS-based frame lookup when Decord cannot seek a video."""
class CausalReader:
    def __init__(self, path, second):
        import av
        self.container = av.open(str(path))
        try:
            stream = self.container.streams.video[0]
            if second:
                self.container.seek(int(second / stream.time_base), stream=stream, backward=True)
            self.frames = (frame for frame in self.container.decode(stream) if frame.pts is not None)
            self.next = next(self.frames, None)
            self.last = None
        except BaseException:
            self.close()
            raise

    def at(self, second):
        while self.next is not None and self.next.pts * self.next.time_base <= second:
            self.last = self.next
            self.next = next(self.frames, None)
        if self.last is None or self.last.pts * self.last.time_base > second:
            raise ValueError(f'No decoded frame available at {second}s')
        return self.last.to_ndarray(format='rgb24'), float(self.last.pts * self.last.time_base)

    def close(self):
        self.container.close()
