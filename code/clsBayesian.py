# Bayesian Challenge Leverage Score model.
# Extends clsCoreFunctions.py with full posterior uncertainty quantification
# using PyMC. Each component of the CLS formula is modeled with an appropriate
# prior and likelihood, and uncertainty propagates through to a posterior
# distribution over CLS values with 92.5% credible intervals.
#
# Credible interval width of 92.5% follows the convention suggested by
# Richard McElreath in "Statistical Rethinking" (2nd ed., 2020). McElreath
# argues that the choice of interval width is arbitrary and that communicating
# the full posterior distribution is preferable to any single interval. The
# 92.5% CI is used here as a pragmatic compromise -- wider than the conventional
# 90% but narrower than 95%, avoiding the false precision implied by round-number
# intervals while remaining easy to interpret. Plus, he is cool and his books and
# videos are awesome.
#
# Chris Hamm
# 2026-04-06

# clsBayesian.py - Function Reference
#
# -----------------------------------------------------------------------------
# get_we_posterior_params(state, we_table, inning_topbot, prior_alpha, prior_beta)
#
#   Look up the Beta posterior parameters for a given game state's WE.
#   Returns (alpha_post, beta_post) for use in PyMC as a Beta distribution.
#
#   The posterior is derived from the Beta-Binomial model used to build
#   the WE table:
#       alpha_post = prior_alpha + n_obs * raw_we_mean
#       beta_post  = prior_beta  + n_obs * (1 - raw_we_mean)
#
#   If the state is not found in the table, returns the prior parameters
#   (prior_alpha, prior_beta) which places all mass near 0.5.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# get_umpire_posterior_params(umpire_id, simple_tendency, prior_alpha, prior_beta)
#
#   Aggregate Beta posterior parameters for an umpire across all grouping
#   cells. Used as the fallback in get_contextual_umpire_posterior_params()
#   when the specific context has fewer than fallback_n_threshold observations.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# get_contextual_umpire_posterior_params(umpire_id, miss_direction, batter_hand,
#                                        pitcher_hand, height_bin,
#                                        simple_tendency, prior_alpha, prior_beta,
#                                        fallback_n_threshold)
#
#   Hierarchical Beta posterior lookup for an umpire's miss propensity in a
#   specific situational context.
#
#   Level 1 -- Specific context:
#       Filters simple_tendency to rows matching
#       (umpire_id, miss_direction, batter_hand, pitcher_hand, height_bin).
#       If the total n_pitches across matching rows >= fallback_n_threshold,
#       computes the Beta posterior from those rows only.
#       This captures tendencies like "CB Bucknor misses low pitches to tall
#       right-handed batters against left-handed pitchers."
#
#   Level 2 -- Aggregate fallback:
#       If the specific context has fewer than fallback_n_threshold pitches,
#       falls back to the aggregate umpire posterior across all cells.
#       This prevents the model from being dominated by 1-2 observations
#       in a rarely-seen context.
#
#   Arguments
#   ---------
#   umpire_id           : int -- MLB umpire person id
#   miss_direction      : str -- "high", "low", "inside", "outside", or "none"
#   batter_hand         : str -- "L" or "R"
#   pitcher_hand        : str -- "L" or "R"
#   height_bin          : str -- "short", "average", or "tall"
#   simple_tendency     : pd.DataFrame -- output of build_simple_tendency_model()
#   prior_alpha         : float -- Beta prior alpha. Default 2.
#   prior_beta          : float -- Beta prior beta. Default 20.
#   fallback_n_threshold: int -- minimum n for specific context. Default 15.
#
#   Returns
#   -------
#   tuple of (alpha_post, beta_post, source)
#       alpha_post : float -- Beta posterior alpha
#       beta_post  : float -- Beta posterior beta
#       source     : str   -- "contextual" or "aggregate" or "prior_only"
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# bayesian_challenge_leverage_score(state, ctx, call_type, we_table,
#                                   simple_tendency, umpire_id,
#                                   miss_direction, height_bin,
#                                   n_samples, n_chains, ci_width, ...)
#
#   Compute a full posterior distribution over the CLS value using PyMC.
#   Uses get_contextual_umpire_posterior_params() for the umpire propensity
#   component, enabling situation-specific inference.
#
#   Model components
#   ----------------
#   WE_stands     ~ Beta(alpha_post_stands,    beta_post_stands)
#   WE_overturned ~ Beta(alpha_post_overturned, beta_post_overturned)
#   ump_propensity ~ Beta(alpha_post_ump,       beta_post_ump)
#       Where the ump posterior parameters come from the hierarchical
#       contextual lookup (specific situation if n >= 15, aggregate fallback).
#
#   delta_WE   = WE_overturned - WE_stands
#   p_overturn = sigmoid(beta_0 + beta_miss * miss_dist + beta_ump * ump + ...)
#   CLS        = p_overturn * delta_WE - C_s
#
#   WARNING: beta_* coefficients are placeholders until Phase 3.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# summarize_bayesian_cls(result)
#
#   Print a formatted summary of the Bayesian CLS result including
#   point estimates, the 92.5% CI (McElreath 2020), posterior probability
#   of challenge, recommendation, and the umpire lookup source used.
# -----------------------------------------------------------------------------

import math
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from pathlib import Path
from clsCoreFunctions import (
    GameState,
    ChallengeContext,
    logistic,
    state_after_overturn,
    state_if_call_stands,
    challenge_conservation_cost,
    encode_base_state,
)

# WE table prior hyperparameters -- must match those used in build_we_table()
# Tuned from alpha=beta=5 to alpha=beta=2 after validation against Tango (2026-04-06)
WE_PRIOR_ALPHA = 2
WE_PRIOR_BETA  = 2

# Umpire tendency prior hyperparameters -- must match those used in
# build_simple_tendency_model(). Asymmetric prior reflects that most
# edge calls are correct -- prior miss rate = 2/22 = ~9%.
UMP_PRIOR_ALPHA = 2
UMP_PRIOR_BETA  = 20

# Credible interval width -- 92.5% following McElreath (2020).
# See module docstring for rationale.
CI_WIDTH = 0.925

# Minimum observations in a specific context before falling back to the
# aggregate umpire posterior. Below this threshold, the specific context
# is too sparse to meaningfully update the prior.
FALLBACK_N_THRESHOLD = 15

BETA_0      = -0.177  # intercept: calibrated 2026-04-09 from observed overturn rate
                      # logit(0.565) - beta_miss * 1.251 = 0.261 - 0.438 = -0.177
                      # 0.565 = observed overturn rate (n≈800 challenges)
                      # 1.251 = mean miss distance of challenged pitches (inches)
                      # umpire term is mean-centered so drops out of calibration: beta_ump * (0.0977 - 0.0977) = 0
                      # previously -0.2996 (error: subtracted beta_ump*LEAGUE_MEAN_UMP
                      # which is already zeroed by centering)
BETA_MISS   =  0.35   # miss distance: larger miss -> higher overturn probability
BETA_UMP    =  1.25   # umpire propensity: more miss-prone umpires -> higher
BETA_BATTER =  0.30   # batter tendency to draw favorable edge calls
BETA_PITCH  = -0.15   # pitcher tendency to earn favorable edge calls
BETA_CATCH  = -0.35   # catcher framing effect
LEAGUE_MEAN_UMP = 0.0977  # league mean umpire miss propensity from simple tendency model
                           # centers the umpire term so BETA_0 reflects overturn rate at
                           # the average umpire. must match league_mean_ump_propensity
                           # in clsCoreFunctions.estimate_overturn_probability()


def get_we_posterior_params(
    state: GameState,
    we_table: pd.DataFrame,
    inning_topbot: str,
    prior_alpha: float = WE_PRIOR_ALPHA,
    prior_beta: float = WE_PRIOR_BETA,
) -> tuple:
    """
    Look up the Beta posterior parameters for a given game state's WE.

    The WE table was built using Beta-Binomial shrinkage. The full posterior
    over WE for a given state is a Beta distribution whose parameters are
    derived by adding the observed data to the prior:

        alpha_post = prior_alpha + n_obs * raw_we_mean
        beta_post  = prior_beta  + n_obs * (1 - raw_we_mean)

    States with many observations will have tight posteriors concentrated
    near the empirical mean. States with few observations will have wide
    posteriors reflecting genuine uncertainty about WE.

    Parameters
    ----------
    state         : GameState
    we_table      : pd.DataFrame -- output of build_we_table()
    inning_topbot : str -- "Top" or "Bot", derived from state.home_team_batting
    prior_alpha   : float -- must match the alpha used in build_we_table()
    prior_beta    : float -- must match the beta used in build_we_table()

    Returns
    -------
    tuple of (alpha_post, beta_post)
        Falls back to (prior_alpha, prior_beta) if state not found.
    """
    assert prior_alpha == WE_PRIOR_ALPHA and prior_beta == WE_PRIOR_BETA, (
        f"WE prior mismatch: get_we_posterior_params called with "
        f"alpha={prior_alpha}, beta={prior_beta} but WE_PRIOR_ALPHA="
        f"{WE_PRIOR_ALPHA}, WE_PRIOR_BETA={WE_PRIOR_BETA}. "
        f"These must match the priors used in build_we_table()."
    )

    base_state = (
        str(int(state.runner_on_1st))
        + str(int(state.runner_on_2nd))
        + str(int(state.runner_on_3rd))
    )

    match = we_table[
        (we_table["inning"]                   == state.inning)
        & (we_table["inning_topbot"]           == inning_topbot)
        & (we_table["score_diff_batting_team"] == state.score_diff_batting_team)
        & (we_table["outs"]                    == state.outs)
        & (we_table["balls"]                   == state.balls)
        & (we_table["strikes"]                 == state.strikes)
        & (we_table["base_state"]              == base_state)
    ]

    if len(match) == 0:
        # state not found in WE table -- use prior only
        print(f"  Warning: game state not found in WE table for Bayesian model. "
              f"Using prior only (WE uncertain near 0.5).")
        return float(prior_alpha), float(prior_beta)

    n_obs       = float(match["n_obs"].iloc[0])
    raw_we_mean = float(match["raw_we_mean"].iloc[0])

    # Beta-Binomial conjugate update: add observed data to the prior.
    # raw_we_mean is the mean bat_win_exp across observed instances of this
    # game state. Treating n_obs * raw_we_mean as pseudo-wins is a valid
    # approximation: more observations tighten the posterior regardless of
    # whether observations are strictly binary. Validated against Tango
    # within 0.012 for all dense states (n > 400).
    alpha_post = prior_alpha + n_obs * raw_we_mean
    beta_post  = prior_beta  + n_obs * (1.0 - raw_we_mean)

    return alpha_post, beta_post


def get_umpire_posterior_params(
    umpire_id: int,
    simple_tendency: pd.DataFrame,
    prior_alpha: float = UMP_PRIOR_ALPHA,
    prior_beta: float = UMP_PRIOR_BETA,
) -> tuple:
    """
    Aggregate Beta posterior parameters for an umpire across all grouping
    cells in the simple tendency model.

    Used as the fallback in get_contextual_umpire_posterior_params() when
    the specific situational context has insufficient observations.

    Parameters
    ----------
    umpire_id       : int
    simple_tendency : pd.DataFrame -- output of build_simple_tendency_model()
    prior_alpha     : float -- must match build_simple_tendency_model() prior
    prior_beta      : float -- must match build_simple_tendency_model() prior

    Returns
    -------
    tuple of (alpha_post, beta_post)
        Falls back to (prior_alpha, prior_beta) if umpire not found.
    """
    ump_rows = simple_tendency[simple_tendency["umpire_id"] == umpire_id]

    if len(ump_rows) == 0:
        return float(prior_alpha), float(prior_beta)

    total_pitches = float(ump_rows["n_pitches"].sum())
    total_misses  = float(ump_rows["n_misses"].sum())

    alpha_post = prior_alpha + total_misses
    beta_post  = prior_beta  + total_pitches - total_misses

    return alpha_post, beta_post


def get_contextual_umpire_posterior_params(
    umpire_id: int,
    miss_direction: str,
    batter_hand: str,
    pitcher_hand: str,
    height_bin: str,
    simple_tendency: pd.DataFrame,
    prior_alpha: float = UMP_PRIOR_ALPHA,
    prior_beta: float = UMP_PRIOR_BETA,
    fallback_n_threshold: int = FALLBACK_N_THRESHOLD,
) -> tuple:
    """
    Hierarchical Beta posterior lookup for an umpire's miss propensity in a
    specific situational context.

    This is the key function enabling situation-specific Bayesian inference.
    For example, CB Bucknor may have an elevated miss rate specifically on
    low pitches to tall right-handed batters -- a tendency that would be
    diluted if we aggregated across all of his pitches.

    Two-level hierarchy
    -------------------
    Level 1 -- Specific context:
        Filters simple_tendency to rows matching
        (umpire_id, miss_direction, batter_hand, pitcher_hand, height_bin).
        If the total n_pitches across matching rows >= fallback_n_threshold (15),
        computes the Beta posterior from those rows only:
            alpha_post = prior_alpha + sum(n_misses in context)
            beta_post  = prior_beta  + sum(n_pitches - n_misses in context)

    Level 2 -- Aggregate fallback:
        If the specific context has fewer than fallback_n_threshold pitches,
        falls back to the aggregate umpire posterior across all cells.
        This prevents the model from being dominated by 1-2 observations.

    The threshold of 15 was chosen to ensure the likelihood has enough data
    to meaningfully update the prior (alpha=2, beta=20) before the specific
    context is used. Below 15 observations the prior dominates anyway and the
    aggregate posterior provides more stable estimates.

    Parameters
    ----------
    umpire_id            : int -- MLB umpire person id
    miss_direction       : str -- "high", "low", "inside", "outside", "none"
    batter_hand          : str -- "L" or "R"
    pitcher_hand         : str -- "L" or "R"
    height_bin           : str -- "short", "average", or "tall"
                           derived from sz_top - sz_bot of the challenged pitch
    simple_tendency      : pd.DataFrame -- output of build_simple_tendency_model()
                           must include height_bin column
    prior_alpha          : float -- Beta prior alpha. Default 2.
    prior_beta           : float -- Beta prior beta. Default 20.
    fallback_n_threshold : int -- minimum n for specific context. Default 15.

    Returns
    -------
    tuple of (alpha_post, beta_post, source)
        alpha_post : float -- Beta posterior alpha
        beta_post  : float -- Beta posterior beta
        source     : str   -- one of:
                         "contextual"  : specific context had >= 15 pitches
                         "aggregate"   : fell back to umpire-wide posterior
                         "prior_only"  : umpire not found in model at all
    """
    # level 1: filter to specific context
    context_rows = simple_tendency[
        (simple_tendency["umpire_id"]        == umpire_id)
        & (simple_tendency["miss_direction"] == miss_direction)
        & (simple_tendency["batter_hand"]    == batter_hand)
        & (simple_tendency["pitcher_hand"]   == pitcher_hand)
        & (simple_tendency["height_bin"]     == height_bin)
    ]

    context_n = int(context_rows["n_pitches"].sum()) if len(context_rows) > 0 else 0

    if context_n >= fallback_n_threshold:
        # sufficient observations in specific context -- use contextual posterior
        total_misses  = float(context_rows["n_misses"].sum())
        total_pitches = float(context_rows["n_pitches"].sum())

        alpha_post = prior_alpha + total_misses
        beta_post  = prior_beta  + total_pitches - total_misses

        return alpha_post, beta_post, "contextual"

    # level 2: fall back to aggregate umpire posterior
    ump_rows = simple_tendency[simple_tendency["umpire_id"] == umpire_id]

    if len(ump_rows) == 0:
        # umpire not in model at all -- use prior only
        print(f"  Warning: umpire {umpire_id} not found in tendency model. "
              f"Using prior only (miss propensity uncertain near 9%).")
        return float(prior_alpha), float(prior_beta), "prior_only"

    total_pitches = float(ump_rows["n_pitches"].sum())
    total_misses  = float(ump_rows["n_misses"].sum())

    alpha_post = prior_alpha + total_misses
    beta_post  = prior_beta  + total_pitches - total_misses

    if context_n > 0:
        print(f"  Info: contextual n={context_n} < threshold ({fallback_n_threshold}). "
              f"Falling back to aggregate posterior for umpire {umpire_id}.")
    else:
        print(f"  Info: no observations for umpire {umpire_id} in context "
              f"({miss_direction}, {batter_hand}, {pitcher_hand}, {height_bin}). "
              f"Falling back to aggregate posterior.")

    return alpha_post, beta_post, "aggregate"


def bayesian_challenge_leverage_score(
    state: GameState,
    ctx: ChallengeContext,
    call_type: str,
    we_table: pd.DataFrame,
    simple_tendency: pd.DataFrame,
    umpire_id: int,
    miss_direction: str,
    height_bin: str,
    batter_hand: str = "R",    # pass from pitch_data["stand"]; default "R" retains old behavior
    pitcher_hand: str = "R",   # pass from pitch_data["p_throws"]; default "R" retains old behavior
    n_samples: int = 4000,
    n_chains: int = 4,            # 4 chains for robust convergence checking via r_hat
    ci_width: float = CI_WIDTH,   # 92.5% following McElreath (2020)
    fallback_n_threshold: int = FALLBACK_N_THRESHOLD,
    prior_alpha_we: float = WE_PRIOR_ALPHA,
    prior_beta_we: float = WE_PRIOR_BETA,
    prior_alpha_ump: float = UMP_PRIOR_ALPHA,
    prior_beta_ump: float = UMP_PRIOR_BETA,
) -> dict:
    """
    Compute a full posterior distribution over CLS using PyMC with
    context-specific umpire propensity inference.

    Uses get_contextual_umpire_posterior_params() for the umpire component,
    enabling the model to capture situation-specific tendencies (e.g. CB
    Bucknor on low pitches to tall batters) when sufficient data exist,
    and gracefully fall back to the aggregate umpire posterior otherwise.

    Three uncertain components modeled jointly:
      1. WE if call stands     -- Beta posterior from WE table
      2. WE if call overturned -- Beta posterior from WE table
      3. Umpire miss propensity -- Beta posterior from contextual tendency lookup

    WARNING: The overturn probability coefficients (BETA_*) are placeholders
    until Phase 3 challenge outcome data becomes available.

    Parameters
    ----------
    state                : GameState
    ctx                  : ChallengeContext
    call_type            : str -- 'called_strike' or 'called_ball'
    we_table             : pd.DataFrame -- output of build_we_table()
    simple_tendency      : pd.DataFrame -- output of build_simple_tendency_model()
                           must include height_bin column
    umpire_id            : int -- MLB umpire person id
    miss_direction       : str -- from pitch_data["miss_direction"] for this pitch
                           "high", "low", "inside", "outside", or "none"
    height_bin           : str -- derived from sz_top - sz_bot of the challenged pitch
                           "short" (< 1.8 ft), "average" (1.8-2.0 ft), "tall" (> 2.0 ft)
    batter_hand          : str -- batter handedness "L" or "R".
                           Pass from pitch_data["stand"]. Default "R".
    pitcher_hand         : str -- pitcher handedness "L" or "R".
                           Pass from pitch_data["p_throws"]. Default "R".
    n_samples            : int -- posterior draws per chain. Default 4000.
    n_chains             : int -- number of independent MCMC chains. Default 4.
                           4 chains provides robust r_hat convergence diagnostics.
                           Use 2 for faster iteration during development.
    ci_width             : float -- credible interval width. Default 0.925.
    fallback_n_threshold : int -- min n for contextual lookup. Default 15.
    prior_alpha_we       : float -- Beta prior alpha for WE. Default 2.
    prior_beta_we        : float -- Beta prior beta for WE. Default 2.
    prior_alpha_ump      : float -- Beta prior alpha for umpire miss rate. Default 2.
    prior_beta_ump       : float -- Beta prior beta for umpire miss rate. Default 20.

    Returns
    -------
    dict with keys:
        cls_mean           : posterior mean CLS
        cls_median         : posterior median CLS
        cls_ci_lower       : lower bound of credible interval
        cls_ci_upper       : upper bound of credible interval
        p_challenge        : posterior probability that CLS > 0
        recommendation     : 'CHALLENGE' or 'DO NOT CHALLENGE'
        we_stands_mean     : posterior mean WE if call stands
        we_over_mean       : posterior mean WE if call overturned
        delta_we_mean      : posterior mean delta WE
        p_overturn_mean    : posterior mean overturn probability
        ump_lookup_source  : 'contextual', 'aggregate', or 'prior_only'
        n_samples          : total posterior samples (n_samples * n_chains)
        trace              : arviz InferenceData -- full posterior trace
    """
    # derive top/bottom inning for WE lookups
    inning_topbot = "Bot" if state.home_team_batting else "Top"

    # compute the two hypothetical game states
    s_stands     = state_if_call_stands(state=state, call_type=call_type)
    s_overturned = state_after_overturn(state=state, call_type=call_type)

    # derive inning_topbot for each resulting state
    topbot_stands     = "Bot" if s_stands.home_team_batting    else "Top"
    topbot_overturned = "Bot" if s_overturned.home_team_batting else "Top"

    # get Beta posterior parameters for each WE lookup
    alpha_we_stands, beta_we_stands = get_we_posterior_params(
        s_stands, we_table, topbot_stands, prior_alpha_we, prior_beta_we
    )
    alpha_we_over, beta_we_over = get_we_posterior_params(
        s_overturned, we_table, topbot_overturned, prior_alpha_we, prior_beta_we
    )

    # get contextual Beta posterior parameters for umpire miss propensity
    # uses the hierarchical lookup: specific context if n >= 15, else aggregate
    if batter_hand not in {"L", "R"}:
        raise ValueError(f"batter_hand must be 'L' or 'R', got {batter_hand!r}")
    if pitcher_hand not in {"L", "R"}:
        raise ValueError(f"pitcher_hand must be 'L' or 'R', got {pitcher_hand!r}")

    alpha_ump, beta_ump, ump_source = get_contextual_umpire_posterior_params(
        umpire_id=umpire_id,
        miss_direction=miss_direction,
        batter_hand=batter_hand,
        pitcher_hand=pitcher_hand,
        height_bin=height_bin,
        simple_tendency=simple_tendency,
        prior_alpha=prior_alpha_ump,
        prior_beta=prior_beta_ump,
        fallback_n_threshold=fallback_n_threshold,
    )

    # fixed quantities
    save_cost        = challenge_conservation_cost(state)
    miss_dist        = float(ctx.miss_distance_inches)
    batter_tendency  = float(ctx.batter_edge_call_tendency)
    pitcher_tendency = float(ctx.pitcher_edge_call_tendency)
    catcher_framing  = float(ctx.catcher_framing_effect)

    # build and sample the PyMC model
    with pm.Model() as cls_model:

        # ------------------------------------------------------------------ #
        # Stochastic nodes                                                    #
        # ------------------------------------------------------------------ #

        # WE posteriors -- tight when n_obs large, wide when sparse
        we_stands = pm.Beta(
            "we_stands",
            alpha=alpha_we_stands,
            beta=beta_we_stands,
        )
        we_overturned = pm.Beta(
            "we_overturned",
            alpha=alpha_we_over,
            beta=beta_we_over,
        )

        # umpire miss propensity -- contextual or aggregate posterior
        # the source is logged in the result dict for transparency
        ump_propensity = pm.Beta(
            "ump_propensity",
            alpha=alpha_ump,
            beta=beta_ump,
        )

        # ------------------------------------------------------------------ #
        # Deterministic nodes                                                 #
        # ------------------------------------------------------------------ #

        # delta WE: value of overturning the call
        delta_we = pm.Deterministic(
            "delta_we",
            we_overturned - we_stands,
        )

        # overturn probability -- WARNING: coefficients are placeholders
        # umpire term is centered on league mean so BETA_0 reflects overturn
        # rate at the average umpire, preserving umpire differentiation on
        # the sigmoid. matches the centering in clsCoreFunctions.py.
        linear_pred = (
            BETA_0
            + BETA_MISS   * miss_dist
            + BETA_UMP    * (ump_propensity - LEAGUE_MEAN_UMP)
            + BETA_BATTER * batter_tendency
            + BETA_PITCH  * pitcher_tendency
            + BETA_CATCH  * catcher_framing
        )
        p_overturn = pm.Deterministic(
            "p_overturn",
            pm.math.sigmoid(linear_pred),
        )

        # CLS: C_s is fixed given the known game state
        cls = pm.Deterministic(
            "cls",
            p_overturn * delta_we - save_cost,
        )

        # ------------------------------------------------------------------ #
        # Posterior sampling                                                  #
        # ------------------------------------------------------------------ #
        trace = pm.sample(
            draws=n_samples,
            tune=1000,             # warmup steps discarded before sampling
            chains=n_chains,       # independent chains for convergence via r_hat
            progressbar=False,
            random_seed=42,
        )

    # extract posterior samples from all chains
    cls_samples = trace.posterior["cls"].values.flatten()

    # 92.5% credible interval -- McElreath (2020)
    ci_lower_pct = (1.0 - ci_width) / 2.0
    ci_upper_pct = 1.0 - ci_lower_pct

    cls_ci_lower = float(np.quantile(cls_samples, ci_lower_pct))
    cls_ci_upper = float(np.quantile(cls_samples, ci_upper_pct))
    cls_mean     = float(np.mean(cls_samples))
    cls_median   = float(np.median(cls_samples))

    # posterior probability that challenge is worth making
    p_challenge = float(np.mean(cls_samples > 0))

    # posterior means for derived quantities
    we_stands_mean  = float(trace.posterior["we_stands"].values.mean())
    we_over_mean    = float(trace.posterior["we_overturned"].values.mean())
    delta_we_mean   = float(trace.posterior["delta_we"].values.mean())
    p_overturn_mean = float(trace.posterior["p_overturn"].values.mean())

    recommendation = "CHALLENGE" if p_challenge > 0.5 else "DO NOT CHALLENGE"

    return {
        "cls_mean":          cls_mean,
        "cls_median":        cls_median,
        "cls_ci_lower":      cls_ci_lower,
        "cls_ci_upper":      cls_ci_upper,
        "p_challenge":       p_challenge,
        "recommendation":    recommendation,
        "we_stands_mean":    we_stands_mean,
        "we_over_mean":      we_over_mean,
        "delta_we_mean":     delta_we_mean,
        "p_overturn_mean":   p_overturn_mean,
        "ump_lookup_source": ump_source,
        "n_samples":         len(cls_samples),
        "trace":             trace,
    }


def summarize_bayesian_cls(result: dict) -> None:
    """
    Print a formatted summary of the Bayesian CLS result.

    Displays the recommendation, posterior probability of challenge,
    point estimates, the 92.5% credible interval (McElreath 2020),
    the umpire lookup source used (contextual vs aggregate), and a
    reminder about placeholder coefficients.

    Parameters
    ----------
    result : dict -- output of bayesian_challenge_leverage_score()
    """
    # infer chain count from total samples and known draws-per-chain
    # n_samples is the total flattened sample count across all chains
    print("=" * 58)
    print("  Bayesian Challenge Leverage Score")
    print("=" * 58)
    print(f"  Recommendation      : {result['recommendation']}")
    print(f"  P(CLS > 0)          : {result['p_challenge']:.1%}  "
          f"(posterior prob. challenge is worth making)")
    print()
    print(f"  CLS posterior mean  : {result['cls_mean']:+.4f}")
    print(f"  CLS posterior median: {result['cls_median']:+.4f}")
    print(f"  92.5% CI            : [{result['cls_ci_lower']:+.4f},  "
          f"{result['cls_ci_upper']:+.4f}]")
    print()
    print(f"  WE if call stands   : {result['we_stands_mean']:.4f}")
    print(f"  WE if overturned    : {result['we_over_mean']:.4f}")
    print(f"  Delta WE (mean)     : {result['delta_we_mean']:+.4f}")
    print(f"  P(overturn) mean    : {result['p_overturn_mean']:.4f}")
    print()
    print(f"  Umpire lookup       : {result['ump_lookup_source']}")
    print(f"  Posterior samples   : {result['n_samples']:,}  "
          f"(total across all chains)")
    print()
    print("  WARNING: overturn probability coefficients are placeholders.")
    print("  Credible intervals reflect WE table and umpire uncertainty only.")
    print("  Absolute CLS values are not calibrated until Phase 3 is complete.")
    print("=" * 58)