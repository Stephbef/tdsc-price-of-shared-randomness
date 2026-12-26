# Numerical checks of the theory

NumPy only, a few seconds to a minute each. The proofs are in the article; these scripts test the statements on cases
whose answer is known. The recorded output of each script is in `*.out.txt`.

| Script | What it checks | In the article |
|---|---|---|
| `09_check_theorems_2_4_5.py` | exact exchange rate for all pairs of laws; Rényi orders; information about the model under random priors; price inequalities for arbitrary rules; exactness of the stable noise and failure of other noises; accepted length of a chain at each price; public part chosen by the observer | Lemma 1(i), Theorems 2, 3 (one round), 4(a), 4(b), 4(d) and 5, Proposition 2 |
| `10_check_round_budget.py` | round budget by exact enumeration for arbitrary rules, and by simulation for SSG; displacement of the output law without public randomness | Theorem 3 (one round), Theorem 2(iv) |
| `11_check_whole_responses.py` | exchange rate for whole responses and for a user who adapts the prompts | Theorem 4(c) |
| `../paper/analysis/check_theorem2.py` | the four parts of Theorem 2 on 15,000 random cases and five exact protocols; closed form of the price of the standard test for two tokens | Theorem 2, Corollary 1, Section IV-B |
| `../paper/analysis/check_proposition1.py` | Algorithm 1 as printed, with four drafters: the texts have the law of the target | Proposition 1 |
| `../paper/analysis/check_theorem3_responses.py` | budget of whole responses, for drafters that know the target and all the public parts from the start | Theorem 3 |
| `../paper/analysis/check_acceptance_limit.py` | price of SSG over the floor of Theorem 2(ii) at high prices: 2 ln 2 for every law | Section V-C |
| `../paper/analysis/price_example.py`, `copula_price.py` | the example with four tokens; price of the Gaussian-copula rule | Fig. 2, Section V-C |
| `../paper/analysis/check_v2_sharper.py` | logarithmic form of the round budget; contexts in which the standard test passes the ceiling | Theorem 3, Section VI-E |

In the recorded output of `11_check_whole_responses.py` the last difference is 2.4 standard errors below zero. With six
other seeds the twelve differences for the adaptive user lie between -0.8 and +1.7 standard errors.

`01` to `08` belong to earlier drafts of the article, which used the notation 1 − γ for the inverse of the price. They are
kept because the registration of E6 refers to the theory report that they accompany.
