"""SurgeChat v0 — a small local chat product built on a frozen Qwen3.5-2B and a
persistent real-token fluctuation field.

Total-parameter budget (hard): official Qwen3.5-2B checkpoint 2.274B frozen +
all of our modules <= 0.726B, total < 3B. The runtime never calls backward,
never uses an optimizer, and runs inference under torch.no_grad()/inference_mode;
the parameter hash is checked before/after each session.
"""

__version__ = "0.1.0"
PRODUCT_NAME = "SurgeChat"
