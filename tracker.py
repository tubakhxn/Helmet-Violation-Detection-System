# Simple tracker using plate text to avoid duplicate logs
import time
class Tracker:
    def __init__(self):
        self.logged_plates = {}
        self.cooldown = 60  # seconds
    def should_log(self, plate):
        now = time.time()
        if not plate:
            return False
        if plate in self.logged_plates and now - self.logged_plates[plate] < self.cooldown:
            return False
        self.logged_plates[plate] = now
        return True
