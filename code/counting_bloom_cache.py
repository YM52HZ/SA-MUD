"""Counting Bloom filters and decision-cache operations for SA-MUD."""
import numpy as np
from sklearn.utils import murmurhash3_32


class CBF:
    def __init__(self, size, hashes=6):
        self.counters = np.zeros(size, dtype=np.uint32)
        self.hashes = hashes

    def positions(self, key):
        # Signed MurmurHash3 modulo reproduces mmh3.hash(url, seed) % size.
        return [murmurhash3_32(key, seed=i) % len(self.counters) for i in range(self.hashes)]

    def contains(self, key):
        return all(self.counters[i] > 0 for i in self.positions(key))

    def add(self, key):
        for i in self.positions(key):
            if self.counters[i] == np.iinfo(np.uint32).max:
                raise OverflowError('CBF counter overflow')
            self.counters[i] += 1

    def remove(self, key):
        # Caller must establish exact registration, never delete mere BF positives.
        for i in self.positions(key):
            if self.counters[i] == 0:
                raise AssertionError('deleting unregistered CBF item')
            self.counters[i] -= 1


class Cache:
    def __init__(self, scheme, budget):
        self.scheme = scheme
        self.mal = CBF(budget if scheme == 'single' else budget//2) if scheme != 'none' else None
        self.ben = CBF(budget//2) if scheme == 'dual' else None
        self.registry = {}
        self.address = {}

    def query(self, key):
        m = bool(self.mal and self.mal.contains(key))
        b = bool(self.ben and self.ben.contains(key))
        return ('malicious' if m else 'benign' if b else None), m, b

    def insert(self, key, label, url=None):
        if self.scheme == 'none' or (self.scheme == 'single' and label != 'malicious'):
            return False
        if key in self.registry:
            assert self.registry[key] == label, 'label change must use correction'
            return False
        self.address[key] = key if url is None else url
        (self.mal if label == 'malicious' else self.ben).add(self.address[key])
        self.registry[key] = label
        return True

    def correct(self, key, label):
        assert key in self.registry
        old = self.registry[key]
        if old == label:
            return False
        url = self.address[key]
        (self.mal if old == 'malicious' else self.ben).remove(url)
        del self.registry[key]
        self.insert(key, label, url)
        return True
