import numpy as np
from tools import StandardScaler

class Satis:
    def __init__(self, Q):
        self.scaler = StandardScaler()
        self.scaler.fit(Q)
        Q = self.scaler.transform(Q)
        
        self.sat = np.array([[0.0 for _ in range(6)] for _ in range(6)])

        for price in range(6):
            for accuracy in range(6):
                self.sat[price][accuracy] = Q[0]
                Q = Q[1:]

        self.vector = self.sat.flatten().tolist()
        # print("****")