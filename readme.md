# Introduction

In this repo, I tried to implement RL finetuning methods on a smaller models (because of compute constraint, I can't run this on bigger models) as my exercise to understand these algorithms.

## Problem Setup

Suppose we have pretrained model that has been finetuned on IMDb reviews (let's denote it as $\pi_{SFT}$). The goal/task is suppose that we give first 2 to 8 tokens of the review -- we want our model to complete the review with a positive sentiment. Because IMDb has both positive and negative reviews, if you give a incomplete review to a $\pi_{SFT}$ model, it gives a positive continuation rougly $53 \%$ of the time.

Therefore, here we do RL finetuning that is change the model such that it writes positive review but then the new model shouldn't be very far from $\pi_{SFT}$.

This is the experiment conducted in DPO paper (Figure 2, Section 6: Controlled Sentiment Generation).

For now, I have implemented DPO, IPO and GRPO. In the next section, I will describe the data generation. For example, how do we generate preferred pairs for DPO, IPO.

## Data Generation

We start with $25000$ training prefxies and $512$ test prefixes. We will first describe how the data is generated for DPO, IPO.

### Offline Pairs

In this, we will have a triplet of the form `(prompt, chosen, rejected)`. `chosen` can be seen as preferred response when compared with `rejected`. The method to generate triplets is as follows

1. Using the $\pi_{SFT}$ model, for each training prefix --- we sample 4 completions. These completions were generated normally that is with temperature $1.0$ and there is no `topk` sampling.
2. Each `prompt + completion` is scored by sentiment model. The sentiment model is a pretrained classifier (`siebert/sentiment-roberta-large-english`). The score $r$ is probability that `prompt + completion` is positive. 
3. So, for each training prefix we have $4$ scores. Now we form $\binom{4}{2} = 6$  pairs. For each pair $(i, j)$ we do the following
    - The highest scored completion becomes `chosen` ($y_{w}$) and the lowest scored completion becomes `rejected`($y_{l}$).
    - Exact scores $r_{i} = r_{j}$ or exact token sequences are ignored.
    - This produces $145295$ preference pairs.

### Online Rollouts

We do this for GRPO. The idea is that GRPO samples fresh completions from the current policy. For each iteration in the training we do the following

1. We sample $P = 64$ prompts from the training prefix list. Then sample a group of $G = 8$ completions per prompt from the current policy $\pi$. So in total we would have $64 \times 8 = 512$ completions per iteration.
2. Score all $512$ completions live with sentiment model and compute the group relative advantages $A_i$ with each group of $8$.


## Implementation Details

For Direct Preference Optimization (DPO), we minimize the following objective

$$
\mathcal{L}_{DPO} = - \log p(y_{w} > y_{l} \mid x)
$$

where

$$
p(y_{w} > y_{l} \mid x) = \sigma\left(\beta \log \frac{\pi(y_{w} \mid x)}{\pi_{SFT}(y_{w} \mid x)} - \beta \log \frac{\pi(y_{l} \mid x)}{\pi_{SFT}(y_{l} \mid x)}\right)
$$

For Identity Preference Optimization (IPO), we minimize the following objective

$$
\mathcal{L}_{IPO} = \left(h - \frac{1}{2\beta}\right)^{2}
$$

where

$$
    h = \log \frac{\pi(y_{w} \mid x)}{\pi_{SFT}(y_{w} \mid x)} - \log \frac{\pi(y_{l} \mid x)}{\pi_{SFT}(y_{l} \mid x)}
$$

For Group Relative Policy Optimization (GRPO), we use the following as group relative advantage

$$
    A_{i} = \frac{r_{i} - \text{mean}(r_{\text{group}})}{\text{std}(r_{\text{group}})}
$$

and minimize the per-token clipped surrogate loss with a KL penalty (using the k3 estimator):

$$
\mathcal{L}_{GRPO} = -\min\big(\rho_t A_i,\, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_i\big) + \beta_{\text{KL}} \left(\frac{\pi_{SFT}}{\pi} - \log \frac{\pi_{SFT}}{\pi} - 1\right), \quad \text{where } \rho_t = \frac{\pi(o_t \mid x, o_{<t})}{\pi_{\text{old}}(o_t \mid x, o_{<t})}
$$

For GRPO Done right (Dr. GRPO) from the paper "Understanding R1-Zero-Like Training: A Critical Perspective", we drop the standard deviation term.

## Results

The following figure shows the reward vs KL for offline methods.

![reward vs KL](results/imdb_dpo/reward_vs_kl.png)

The table shows the quantified values

| Method | Hyper-parameter | Final Reward $p(\text{positive})$ | Final KL (nats) |
|---|---|---|---|
| SFT ($\pi_{\text{ref}}$) | — | 0.527 | 0.00 |
| **DPO** | $\beta = 5$ | 0.732 | 0.42 |
| **DPO** | $\beta = 1$ | 0.844 | 1.20 |
| **DPO** | $\beta = 0.1$ | 0.996 | 11.58 |
| **DPO** | $\beta = 0.05$ | 0.999 | 19.94 |
| **IPO** | $\beta = 0.5$ | 0.609 | 0.10 |
| **IPO** | $\beta = 0.1$ | 0.852 | 1.35 |
| **IPO** | $\beta = 0.05$ | 0.944 | 3.26 |
| **IPO** | $\beta = 0.01$ | 0.995 | 16.53 |
| Preferred-FT | — | 0.636 | 0.24 |
| Unlikelihood | $\alpha = 0.5$ | 0.908 | 2.29 |

As we can see, SFT has a reward of only $0.527$ but then KL is $0$. As we allow more KL divergence, the final reward goes up.

For GRPO, the following table shows the results

| Method | KL Coefficient | Final Reward $p(\text{positive})$ | Final KL (nats) | Groups with std < 0.01 (last 50 iters) |
|---|---|---|---|---|
| **GRPO** | $\beta_{\text{KL}} = 0.01$ | 0.997 | 14.23 | 97% |
| **GRPO** | $\beta_{\text{KL}} = 0.04$ | 0.977 | 7.18 | 92% |
| **GRPO** | $\beta_{\text{KL}} = 0.2$ | 0.860 | 1.67 | 53% |
| **Dr. GRPO** | $\beta_{\text{KL}} = 0.04$ | 0.897 | 1.96 | 58% |


The following figure shows the training curves for DPO.

![DPO training curves](results/imdb_dpo/dpo_training_curves.png)

The following figure compares DPO and GRPO on the same Reward vs. KL, followed by the GRPO training curves.

![DPO vs GRPO](results/imdb_grpo/reward_vs_kl_dpo_vs_grpo.png)

![GRPO training curves](results/imdb_grpo/grpo_training_curves.png)

## Upcoming Plan

I've observed that for last 2 years, there has good amount of work in RL finetuning for diffusion and flow models. I don't have complete understanding of how that works --- I'm planning to go through them and implement.

One thing is for these models calculating the probabilities of generated sample is tough because one has to integrate the trajectory. So I know, these works do something different.


