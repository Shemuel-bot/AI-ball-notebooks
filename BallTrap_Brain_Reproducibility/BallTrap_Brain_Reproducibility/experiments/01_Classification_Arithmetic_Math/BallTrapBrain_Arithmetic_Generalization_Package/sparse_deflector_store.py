"""Memory-efficient representation of the same BallTrapBrain deflector list.

The virtual network has exactly D nodes. Each has its own destination and value;
unspecified nodes are default blank sinks [node, -1000000000]. The existing
BallTrapBrain.walk implementation reads it via ordinary numeric indexing.
This stores the identical table sparsely and does not change the network's
structure, hashing, walk, physics, or inference algorithm.
"""
class SparseDeflectorList:
    def __init__(self, length, entries=None, stop_energy=-1_000_000_000):
        self.length=int(length)
        self.entries={} if entries is None else entries
        self.stop_energy=int(stop_energy)
    def __len__(self):
        return self.length
    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(self.length))]
        if not isinstance(key, (int,)):
            key=int(key)
        if not 0<=key<self.length:
            raise IndexError(key)
        return self.entries.get(key, (key,self.stop_energy))
    def __setitem__(self, key, value):
        if not 0<=key<self.length:
            raise IndexError(key)
        self.entries[int(key)]=[int(value[0]),value[1]]
