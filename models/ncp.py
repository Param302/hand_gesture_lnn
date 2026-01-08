import torch
import torch.nn as nn
from ncps.torch import LTC
from ncps.wirings import AutoNCP

class NCPSModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(NCPSModel, self).__init__()
        
        # 1. Define the Wiring (The "Brain Structure")
        # AutoNCP creates that sparse, worm-like diagram you saw!
        # It connects 32 inputs -> 64 inter-neurons -> 5 outputs
        # includes = Sensory neurons (input layer) + Inter neurons + Command neurons + Motor neurons (output layer)
        wiring = AutoNCP(hidden_size, output_size)
        
        # 2. The Liquid Network
        # The library handles the 'dt', the 'sigmoid', and the 'ODE solver' for us.
        self.ltc = LTC(input_size, wiring, batch_first=True)
        
    def forward(self, x, t):
        # x: (Batch, Time, Features)
        # t: (Batch, Time) -> The library expects raw times or usually handles constant dt internally
        # not passing t because time is uniform in our case.
        output, final_hidden_state = self.ltc(x)
        
        return output