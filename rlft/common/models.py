"""Model loading.

Hub kernels are disabled on purpose. With the `kernels` package installed,
transformers>=5 swaps some layers for Hub kernels when `model.train()` is
called. Under bf16 autocast those kernels are numerically different from the
default path, so a policy that was put in train mode no longer matches its
frozen reference copy: log pi != log pi_ref at step 0 (we measured up to ~1
logit), which silently biases DPO's log-ratios. Policy and reference must run
identical code.
"""

from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification


def load_causal_lm(path: str, **kw):
    return AutoModelForCausalLM.from_pretrained(path, use_kernels=False, **kw)


def load_classifier(path: str, **kw):
    return AutoModelForSequenceClassification.from_pretrained(path, use_kernels=False, **kw)
