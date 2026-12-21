import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        # TODO: store d_head, create q/k/v/out projections (all bias=False)
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.linear_q = nn.Linear(d_model, d_model, bias=False)
        self.linear_k = nn.Linear(d_model, d_model, bias=False)
        self.linear_v = nn.Linear(d_model, d_model, bias=False)
        self.linear_out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        # x: (B, T, d_model); mask: (T, T) of 0 and -inf, or None
        # TODO: project, reshape into heads, scaled dot-product, mask, softmax, combine, reshape back, out_proj
        B, T, _ = x.shape
        Q = self.linear_q(x)
        K = self.linear_k(x)
        V = self.linear_v(x)

        Q = Q.reshape(B, T, self.num_heads, self.d_head).transpose(1,2)
        K = K.reshape(B, T, self.num_heads, self.d_head).transpose(1,2)
        V = V.reshape(B, T, self.num_heads, self.d_head).transpose(1,2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_head) ** (1/2)
        if mask != None:
            # mask = mask.reshape(1,1,T,T)
            attn = attn + mask
        attn_score = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn_score, V)
        out = out.transpose(1,2).reshape(B, T, _)
        out = self.linear_out(out)
        return out

