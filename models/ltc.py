import torch
import torch.nn as nn


class LTCCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(LTCCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.A = nn.Parameter(torch.ones(hidden_size))
        self.tau = nn.Parameter(torch.ones(hidden_size))

        self.f = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h, dt):
        combined = torch.cat((x, h), dim=-1)
        gate = torch.sigmoid(self.f(combined))

        # Numerical Stability Constraints
        # Ensure tau is positive and bounded
        # Tau must be > 0. We enforce this using absolute value + epsilon
        # A small epsilon (1e-6) prevents division by zero
        curr_tau = torch.abs(self.tau) + 1e-6

        num = h + dt * gate * self.A
        den = 1 + dt * ((1.0 / curr_tau) + gate)

        # Clamp denominator to avoid division by zero
        den = torch.clamp(den, min=1e-6)

        h_new = num / den
        return h_new


class LTCModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LTCModel, self).__init__()

        self.ltc_cell = LTCCell(input_size, hidden_size)
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(self, x, t):
        batch_size, seq_len, _ = x.size()
        h_state = torch.zeros(
            batch_size, self.ltc_cell.hidden_size, device=x.device)

        outputs = []
        for i in range(seq_len):
            input_t = x[:, i, :]
            dt = t[:, i].unsqueeze(-1)
            h_state = self.ltc_cell(input_t, h_state, dt)
            outputs.append(h_state.unsqueeze(1))

        outputs = torch.cat(outputs, dim=1)
        logits = self.readout(outputs)
        return logits
