# Core functions for the Challenge Leverage Score (CLS) model.
# This module contains all data structures, state transition logic,
# win expectancy estimation, and the CLS formula itself.
# Imported by challengeLeverageScore.ipynb at runtime.
# Chris Hamm
# 2026-04-05

# clsCoreFunctions.py - Function Reference
#
# -----------------------------------------------------------------------------
# GameState (dataclass)
#
#   Full description of the game situation at the moment a challenge
#   decision must be made.
#
#   Fields
#   ------
#   inning : int
#       Current half-inning (1 = top of 1st, etc.)
#   score_diff_batting_team : int
#       Run differential from the batting team's perspective.
#       Positive = batting team leads, negative = trailing.
#       Negated on every inning transition so it always reflects
#       the team currently at the plate.
#   outs : int
#       Outs in the current half-inning (0, 1, or 2).
#   balls : int
#       Balls in the current plate appearance (0-3).
#   strikes : int
#       Strikes in the current plate appearance (0-2).
#   runner_on_1st / runner_on_2nd / runner_on_3rd : bool
#       True if a runner occupies the base.
#   challenges_remaining : int
#       Challenges the batting team has available. Default 1.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# ChallengeContext (dataclass)
#
#   Pitch-level features used to estimate the probability that a challenged
#   call will be overturned.
#
#   Fields
#   ------
#   miss_distance_inches : float
#       Distance from the nearest strike-zone edge in inches.
#       Larger = more clearly missed = higher overturn probability.
#   umpire_miss_propensity : float
#       Shrinkage-estimated rate at which this umpire misses edge calls.
#       Sourced from the umpire tendency model (umpireTendencies.py).
#       Range 0-1.
#   batter_edge_call_tendency : float
#       Batter's historical edge-call effect on the logit scale. Default 0.0.
#   pitcher_edge_call_tendency : float
#       Pitcher's historical edge-call effect on the logit scale. Default 0.0.
#   catcher_framing_effect : float
#       Catcher framing influence on the umpire on the logit scale.
#       Negative = framing works against the batting team. Default 0.0.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# logistic(x)
#
#   Standard logistic (sigmoid) function. Maps any real number to (0, 1).
#   Used as the link function for the overturn probability model and the
#   win expectancy logistic approximation.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# advance_inning(state)
#
#   Transition to the next half-inning after the third out is recorded.
#   Clears runners, resets count, increments inning, and negates
#   score_diff_batting_team so it always reflects the new batting team.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# apply_walk(state)
#
#   Advance runners and batter on ball four. Only forced runners advance
#   (chain must be unbroken from 1st base). Resets count for next batter.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# apply_strikeout(state)
#
#   Record an out and reset the count. Calls advance_inning() if this
#   is the third out.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# estimate_overturn_probability(ctx, beta_*)
#
#   Estimate P(overturn | x) using a logistic regression model.
#
#   WARNING: All beta coefficients are PLACEHOLDERS. They must be fit
#   to historical challenge outcome data before this model produces
#   calibrated probabilities. See notes.md Phase 3.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# estimate_win_expectancy(state, we_table, ...)
#
#   Estimate the batting team's win expectancy for the given game state.
#
#   Two modes:
#     Lookup table (recommended): pass we_table from build_we_table().
#     Logistic approximation (default): pass we_table=None.
#
#   WARNING: The logistic approximation saturates too slowly at extremes.
#   Always pass we_table in production use.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# state_after_overturn(state, call_type)
#
#   Return the game state if the challenged call is overturned.
#   call_type: 'called_strike' (becomes ball) or 'called_ball' (becomes strike).
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# state_if_call_stands(state, call_type)
#
#   Return the game state if the original call stands.
#   Symmetric to state_after_overturn -- the two swap which outcome
#   is the consequential one.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# estimate_delta_win_expectancy(state, call_type, we_table)
#
#   Compute WE under both possible outcomes and return their difference.
#   delta_WE = WE(overturned) - WE(stands). Can be negative.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# challenge_conservation_cost(state, lambda_0, closeness_decay)
#
#   Approximate the opportunity cost of spending a challenge now rather
#   than saving it for a potentially higher-leverage situation later.
#
#   C_s = lambda_0 * (9-i)/9 * exp(-k|d|) * 1/r
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# challenge_leverage_score(state, ctx, call_type, we_table)
#
#   Compute the Challenge Leverage Score and issue a recommendation.
#
#   CLS = P(overturn | x) * delta_WE - C_s(i, d, r)
#   Challenge if CLS > 0.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# encode_base_state(df)
#
#   Encode the three runner booleans into a single string key for WE table
#   lookups. "000" = bases empty, "111" = bases loaded.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# build_we_table(df, prior_alpha, prior_beta, save_csv)
#
#   Build an empirical Win Expectancy lookup table from Statcast data.
#   Groups by full game state and averages bat_win_exp directly from
#   Statcast, then applies Beta-Binomial shrinkage.
#
#   Parameters
#   ----------
#   df         : pd.DataFrame — output of build_dataset() from statCastPull.py.
#                Must contain bat_win_exp, inning, score_diff_batting_team,
#                outs, balls, strikes, runner_on_1st, runner_on_2nd, runner_on_3rd.
#   prior_alpha: float — Beta prior alpha. Default 2.
#   prior_beta : float — Beta prior beta. Default 2.
#   save_csv   : bool  — save to data/win_expectancy_table.csv. Default False.
#
#   Returns
#   -------
#   pd.DataFrame
#       WE table keyed on (inning, score_diff_batting_team, outs, balls,
#       strikes, base_state) with we_estimate column.
# -----------------------------------------------------------------------------

import math
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Dict
from tqdm.notebook import tqdm

DATA_DIR = Path("../data")


@dataclass
class GameState:
    """
    Full description of the game situation at the moment a challenge
    decision must be made.

    score_diff_batting_team : signed run differential from the perspective
        of the team currently at bat. Positive means the batting team leads,
        negative means they trail. After every half-inning this value is
        negated so it always reflects whoever is currently at the plate.
    challenges_remaining : number of challenges the batting team has left.
        MLB grants one challenge per team; a successful challenge returns it.
        Defaults to 1.
    """
    inning: int                      # current half-inning (1 = top of 1st, etc.)
    score_diff_batting_team: int     # run diff from batting team's POV (+ = leading)
    outs: int                        # outs in the current half-inning (0, 1, or 2)
    balls: int                       # balls in the current plate appearance (0-3)
    strikes: int                     # strikes in the current plate appearance (0-2)
    runner_on_1st: bool              # True if a runner occupies first base
    runner_on_2nd: bool              # True if a runner occupies second base
    runner_on_3rd: bool              # True if a runner occupies third base
    challenges_remaining: int = 1    # challenges the batting team has available
    home_team_batting: bool = False  # True if the home team is currently at bat
                                     # used to distinguish top/bottom inning in WE lookup


@dataclass
class ChallengeContext:
    """
    Pitch-level features used to estimate the probability that a challenged
    call will be overturned.

    All tendency/effect fields are on the logit scale and default to 0.0
    (no effect) so the model degrades gracefully when data is unavailable.
    """
    miss_distance_inches: float       # distance from nearest strike-zone edge, in inches
                                      # larger = more clearly missed = higher overturn probability
    umpire_miss_propensity: float     # shrinkage-estimated rate at which this umpire
                                      # misses edge calls; from umpireTendencies.py (0-1)
    batter_edge_call_tendency: float = 0.0    # batter's historical edge-call effect (logit scale)
    pitcher_edge_call_tendency: float = 0.0   # pitcher's historical edge-call effect (logit scale)
    catcher_framing_effect: float = 0.0       # catcher framing influence on the umpire (logit scale)
                                               # negative = framing works against the batting team


def logistic(x: float) -> float:
    """
    Standard logistic (sigmoid) function. Maps any real number to (0, 1).
    Used as the link function for both the overturn probability model
    and the win expectancy approximation.

        logistic(0)    = 0.5   (neutral)
        logistic(+inf) -> 1.0
        logistic(-inf) -> 0.0
    """
    return 1.0 / (1.0 + math.exp(-x))


def advance_inning(state: GameState) -> GameState:
    """
    Transition to the next half-inning after the third out is recorded.

    Five things happen:
      1. Inning counter increments ONLY when moving from the bottom half
         to the top of the next inning (home_team_batting was True).
         Top -> Bottom of the same inning: inning stays the same.
      2. home_team_batting is toggled: the team that was fielding now bats.
      3. Outs, balls, and strikes reset to 0.
      4. All base runners are cleared.
      5. score_diff_batting_team is negated -- the team that was fielding
         is now batting, so the sign of the lead/deficit flips.

    The WE table is keyed on (inning, inning_topbot). Incrementing inning
    when moving Top -> Bottom would look up inning N+1 Bot instead of
    inning N Bot, producing a systematically wrong WE estimate for any
    challenged call that triggers a third-out strikeout in the top half.

    This function was missing from the original draft, which caused
    strikeouts recording the third out to leave the game in an impossible
    state (outs == 3, runners still on base, no inning change).
    """
    # inning increments only on Bottom -> Top transition (home team was batting)
    # Top -> Bottom stays in the same inning number
    new_inning = state.inning + 1 if state.home_team_batting else state.inning

    return replace(
        state,
        inning=new_inning,
        home_team_batting=not state.home_team_batting,  # toggle: fielding team now bats
        outs=0,
        balls=0,
        strikes=0,
        runner_on_1st=False,
        runner_on_2nd=False,
        runner_on_3rd=False,
        # negate: what was a 2-run lead becomes a 2-run deficit for the new batting team
        score_diff_batting_team=-state.score_diff_batting_team,
    )


def apply_walk(state: GameState) -> GameState:
    """
    Advance runners and batter on ball four (walk).

    Forced advance rule: a runner is only forced to advance if every base
    between home and their current base is occupied (unbroken chain).
    Runners not in the forced chain stay put.

    Examples:
      - Bases empty    : batter to 1st; no other movement
      - Runner on 1st  : batter to 1st, runner forced to 2nd
      - Runner on 2nd  : batter to 1st, runner on 2nd stays (not forced)
      - Runner on 3rd  : batter to 1st, runner on 3rd stays (not forced)
      - 1st and 2nd    : batter to 1st, 1st->2nd, 2nd->3rd (all forced)
      - 1st and 3rd    : batter to 1st, 1st->2nd, 3rd stays
      - 2nd and 3rd    : batter to 1st, neither forced; bases now loaded
      - Bases loaded   : batter to 1st, all advance, runner on 3rd scores

    Count is always reset to 0-0 for the next batter.
    """
    r1, r2, r3 = state.runner_on_1st, state.runner_on_2nd, state.runner_on_3rd
    score_diff = state.score_diff_batting_team

    if r1 and r2 and r3:
        # bases loaded: every runner is forced; runner on 3rd scores
        new_r1, new_r2, new_r3 = True, True, True
        score_diff += 1
    elif r1 and r2:
        # 1st and 2nd occupied: chain is unbroken, all three forced to advance
        new_r1, new_r2, new_r3 = True, True, True
    elif r1 and r3:
        # 1st and 3rd: runner on 1st is forced to 2nd; runner on 3rd is NOT forced
        new_r1, new_r2, new_r3 = True, True, True
    elif r1:
        # 1st only: runner on 1st forced to 2nd; batter takes 1st
        new_r1, new_r2, new_r3 = True, True, False
    elif r2 and r3:
        # 2nd and 3rd with no one on 1st: neither runner is forced
        new_r1, new_r2, new_r3 = True, True, True
    elif r2:
        # 2nd only: not forced; batter takes 1st
        new_r1, new_r2, new_r3 = True, True, False
    elif r3:
        # 3rd only: not forced; batter takes 1st
        new_r1, new_r2, new_r3 = True, False, True
    else:
        # bases empty: batter takes 1st
        new_r1, new_r2, new_r3 = True, False, False

    return replace(
        state,
        balls=0,                          # count resets for next batter
        strikes=0,
        runner_on_1st=new_r1,
        runner_on_2nd=new_r2,
        runner_on_3rd=new_r3,
        score_diff_batting_team=score_diff,
    )


def apply_strikeout(state: GameState) -> GameState:
    """
    Record a strikeout: increment outs and reset the count.

    If this is the third out, call advance_inning() to clear runners,
    reset the count, and flip score_diff to the new batting team's POV.

    This inning-transition logic was the primary bug in the original draft --
    the old code incremented outs without checking whether the half-inning
    had ended, leaving outs == 3 as a valid (but impossible) game state.
    """
    new_outs = state.outs + 1
    new_state = replace(state, outs=new_outs, balls=0, strikes=0)

    if new_outs >= 3:
        # third out recorded -- half-inning is over
        new_state = advance_inning(new_state)

    return new_state


def estimate_overturn_probability(
    ctx: ChallengeContext,
    beta_0: float = -0.177,      # intercept: calibrated 2026-04-09 from observed overturn rate
                                 # logit(0.565) - beta_miss * 1.251 = 0.261 - 0.438 = -0.177
                                 # 0.565 = observed overturn rate (n≈800 challenges)
                                 # 1.251 = mean miss distance of challenged pitches (inches)
                                 # umpire term is mean-centered so drops out of calibration: beta_ump * (0.0977 - 0.0977) = 0
                                 # previously -0.2996 (error: subtracted beta_ump*LEAGUE_MEAN_UMP
                                 # which is already zeroed by centering)
    beta_miss: float = 0.35,     # larger miss distance -> higher overturn probability
    beta_ump: float = 1.25,      # umpires with higher miss propensity -> more likely to be wrong
    beta_batter: float = 0.30,   # batter tendency to draw favorable edge calls
    beta_pitcher: float = -0.15, # pitcher tendency to earn favorable edge calls (works against batter)
    beta_catcher: float = -0.35, # catcher framing reduces apparent miss (works against overturn)
    league_mean_ump_propensity: float = 0.0977,  # league mean from simple tendency model
                                                  # centers umpire term so beta_0 reflects
                                                  # overturn rate at the average umpire.
                                                  # bad umpires get positive deviation,
                                                  # good umpires get negative deviation.
                                                  # decouples intercept calibration from
                                                  # umpire spread -- update if league mean changes.
) -> float:
    """
    Estimate P(overturn | x) using a logistic regression model.

    Model form:
        logit(p) = beta_0
                 + beta_miss    * miss_distance_inches
                 + beta_ump     * (umpire_miss_propensity - league_mean_ump_propensity)
                 + beta_batter  * batter_edge_call_tendency
                 + beta_pitcher * pitcher_edge_call_tendency
                 + beta_catcher * catcher_framing_effect

    The umpire term is mean-centered so that beta_0 alone controls the base
    overturn rate at the league-average umpire. This decouples the intercept
    calibration from the umpire propensity spread -- raising beta_0 no longer
    compresses umpire differentiation on the sigmoid.

    NOTE: beta_0 has been calibrated from the 2026 observed overturn rate
    (56.5%, n≈800 challenges as of 2026-04-09) accounting for mean predictor
    values at challenge time. All other beta coefficients remain placeholders
    pending pitch-level logistic regression. See notes.md Phase 3.

    Returns
    -------
    float
        Probability of overturn in (0, 1).
    """
    # compute the linear combination (log-odds).
    # umpire term is centered on the league mean so that the intercept
    # reflects the overturn rate for a league-average umpire, and
    # individual umpire deviations are preserved on the sigmoid.
    z = (
        beta_0
        + beta_miss    * ctx.miss_distance_inches
        + beta_ump     * (ctx.umpire_miss_propensity - league_mean_ump_propensity)
        + beta_batter  * ctx.batter_edge_call_tendency
        + beta_pitcher * ctx.pitcher_edge_call_tendency
        + beta_catcher * ctx.catcher_framing_effect
    )
    # apply the logistic link to convert log-odds to probability
    return logistic(z)


def estimate_win_expectancy(
    state: GameState,
    we_table: pd.DataFrame = None,    # pass build_we_table() output to use empirical table
                                       # pass None to use the logistic approximation
    base_runner_weight: float = 0.030,  # marginal WE value of a runner on base
    out_weight: float = -0.060,         # each out reduces win probability
    ball_weight: float = 0.015,         # each ball slightly favors the batter
    strike_weight: float = -0.020,      # each strike slightly favors the pitcher
    inning_weight: float = 0.010,       # later innings increase leverage slightly
    score_weight: float = 0.120,        # run differential is the dominant driver
) -> float:
    """
    Estimate the batting team's win expectancy for the given game state.

    Two modes controlled by the we_table argument:

    Lookup table mode (recommended once the table is built)
    --------------------------------------------------------
    Pass the DataFrame returned by build_we_table() as we_table.
    The function looks up the exact game state in the table and returns
    the shrinkage-adjusted empirical WE estimate. If the exact state is
    not found in the table (unseen combination), it falls back to the
    logistic approximation and prints a warning.

    The lookup uses inning_topbot derived from state.home_team_batting
    because top and bottom of the same inning with the same score are
    fundamentally different game states -- the home team has last-at-bat
    advantage so a tie game in the bottom of the 9th is worth more to
    the batting team than the same tie game in the top of the 9th.

    Logistic approximation mode (default)
    --------------------------------------
    If we_table is None the function uses a hand-tuned logistic model.
    This is directionally correct (tied game -> 0.50) but saturates
    too slowly at extremes. Use this mode during development before the
    table is built.

    WARNING: PLACEHOLDER -- the logistic approximation saturates too slowly
    at extremes (e.g. down 5 in the 9th returns ~0.33 instead of near 0).
    Replace by passing a we_table built from historical Statcast data.
    The table should live at data/win_expectancy_table.csv.

    Returns
    -------
    float
        Batting team's estimated win probability in (0, 1).
    """
    if we_table is not None:
        # encode the current state's base configuration as a 3-character string
        base_state = (
            str(int(state.runner_on_1st))
            + str(int(state.runner_on_2nd))
            + str(int(state.runner_on_3rd))
        )

        # derive top/bottom inning from home_team_batting for the WE table lookup.
        # the home team has last-at-bat advantage so top and bottom of the same
        # inning with the same score are fundamentally different game states.
        inning_topbot = "Bot" if state.home_team_batting else "Top"

        # look up the exact game state in the table by matching all seven keys
        match = we_table[
            (we_table["inning"]                   == state.inning)
            & (we_table["inning_topbot"]           == inning_topbot)
            & (we_table["score_diff_batting_team"] == state.score_diff_batting_team)
            & (we_table["outs"]                    == state.outs)
            & (we_table["balls"]                   == state.balls)
            & (we_table["strikes"]                 == state.strikes)
            & (we_table["base_state"]              == base_state)
        ]

        if len(match) == 1:
            # exact match found -- return the shrinkage-adjusted empirical estimate
            return float(match["we_estimate"].iloc[0])

        # state not found in the table -- fall back to logistic approximation
        print(
            f"  Warning: game state not found in WE table, using logistic approximation. "
            f"State: inning={state.inning}, inning_topbot={inning_topbot}, "
            f"score_diff={state.score_diff_batting_team}, "
            f"outs={state.outs}, balls={state.balls}, strikes={state.strikes}, "
            f"base_state={base_state}"
        )

    # logistic approximation -- used when we_table is None or state not found
    # weighted sum of base-runner value (higher bases are worth more)
    runner_score = (
        1.00 * int(state.runner_on_1st)
        + 1.25 * int(state.runner_on_2nd)
        + 1.60 * int(state.runner_on_3rd)
    )

    # linear combination of all game-state features
    z = (
        score_weight         * state.score_diff_batting_team   # dominant term
        + inning_weight      * (state.inning - 1)              # 0-indexed so inning 1 = 0
        + base_runner_weight * runner_score
        + out_weight         * state.outs
        + ball_weight        * state.balls
        + strike_weight      * state.strikes
    )

    return logistic(z)


def state_if_call_stands(state: GameState, call_type: str) -> GameState:
    """
    Return the game state if the original call stands (no challenge issued,
    or challenge fails).

    call_type options
    -----------------
    'called_strike' : strike stands -> count moves toward strikeout.
                      If this is strike three, apply_strikeout() is called.
    'called_ball'   : ball stands -> count moves toward walk.
                      If this is ball four, apply_walk() is called.

    This is symmetric to state_after_overturn() -- the two functions swap
    which outcome is the consequential one.
    """
    # NOTE: challenges_remaining is not modified here.
    # The caller is responsible for decrementing it before any subsequent
    # CLS evaluation. A successful overturn restores the challenge per MLB
    # rules; that logic belongs in the calling layer, not in state transitions.
    if call_type not in {"called_strike", "called_ball"}:
        raise ValueError("call_type must be 'called_strike' or 'called_ball'")

    if call_type == "called_strike":
        # strike stands -> if already at strike two, this is strike three
        return apply_strikeout(state) if state.strikes == 2 else replace(state, strikes=state.strikes + 1)
    else:
        # ball stands -> if already at ball three, this is ball four
        return apply_walk(state) if state.balls == 3 else replace(state, balls=state.balls + 1)


def estimate_delta_win_expectancy(
    state: GameState,
    call_type: str,
    we_table: pd.DataFrame = None,
) -> Dict[str, float]:
    """
    Compute WE under both possible outcomes and return their difference.

    This is the delta_WE term in the CLS formula:
        delta_WE = WE(state_overturned) - WE(state_stands)

    A positive delta_WE means overturning the call helps the batting team.
    A negative delta_WE means overturning the call hurts the batting team.

    Returns
    -------
    dict with keys:
        we_if_call_stands : WE for the batting team if the call is not overturned.
        we_if_overturned  : WE for the batting team if the call is overturned.
        delta_we          : we_if_overturned - we_if_call_stands.
    """
    # compute both hypothetical game states
    s_stand    = state_if_call_stands(state=state, call_type=call_type)
    s_overturn = state_after_overturn(state=state, call_type=call_type)

    # estimate win expectancy in each resulting state
    we_stand    = estimate_win_expectancy(s_stand,    we_table=we_table)
    we_overturn = estimate_win_expectancy(s_overturn, we_table=we_table)

    return {
        "we_if_call_stands": we_stand,
        "we_if_overturned":  we_overturn,
        "delta_we":          we_overturn - we_stand,
    }


def challenge_conservation_cost(
    state: GameState,
    lambda_0: float = 0.015,        # baseline cost scale -- tune to historical data
    closeness_decay: float = 0.60,  # how quickly cost falls off as game becomes a blowout
    extra_inning_factor: float = 0.05,  # fraction of lambda_0 used as cost in extra innings
                                         # low because the challenge resets at the start of
                                         # each extra inning so saving it has little value
) -> float:
    """
    Approximate the opportunity cost of spending a challenge now rather
    than saving it for a potentially higher-leverage situation later.

    Innings 1-9 formula:
        C_s = lambda_0 * inning_factor * closeness_factor * challenge_factor

    inning_factor = (9 - inning) / 9
        Decreases linearly as the game progresses. Earlier in the game
        there are more future plate appearances where a saved challenge
        might be valuable.

    closeness_factor = exp(-k * |score_diff|)
        Decays exponentially as the game becomes less competitive.
        In a tie game this equals 1.0 (maximum value).

    challenge_factor = 1 / challenges_remaining
        When only one challenge remains, using it has higher marginal cost.
        max() prevents division by zero.

    Extra innings (inning >= 10):
        Cost drops to lambda_0 * extra_inning_factor because the challenge
        resets at the start of each extra inning. Saving a challenge until
        the next inning has little value since a fresh one will be available
        anyway. A small non-zero cost is retained to discourage frivolous
        challenges within the inning.

        The closeness_factor still applies in extra innings -- a blowout
        in extras is still a blowout.

    challenges_remaining = 0:
        Returns 0.0 immediately. No challenge is available so there is no
        opportunity cost to evaluate. The CLS model should not be called
        when challenges_remaining = 0 but this handles it gracefully.

    Returns
    -------
    float
        Estimated opportunity cost of issuing a challenge, in WE units.
    """
    # no challenges available -- no cost to compute
    if state.challenges_remaining <= 0:
        return 0.0

    # blowouts -> a saved challenge is worth less because the game is decided
    # this factor applies in both regulation and extra innings
    closeness_factor = math.exp(-closeness_decay * abs(state.score_diff_batting_team))

    if state.inning >= 10:
        # extra innings -- challenge resets each inning so conservation cost
        # is near zero. retain a small fraction to discourage frivolous use.
        return lambda_0 * extra_inning_factor * closeness_factor

    # regulation innings 1-9
    # later innings -> fewer remaining opportunities to use a saved challenge
    # Reaches exactly 0.0 in the 9th inning (regulation) -- intentional.
    # No future half-innings remain to save the challenge for.
    # Does not account for remaining PAs within the current half-inning;
    # that refinement is left for a future version.
    inning_factor = max(0.0, (9 - state.inning) / 9.0)

    # fewer remaining challenges -> each one is more precious
    challenge_factor = 1.0 / max(state.challenges_remaining, 1)

    return lambda_0 * inning_factor * closeness_factor * challenge_factor


def challenge_leverage_score(
    state: GameState,
    ctx: ChallengeContext,
    call_type: str,
    we_table: pd.DataFrame = None,    # optional empirical WE table from build_we_table()
                                       # pass None to use the logistic approximation
) -> Dict[str, float]:
    """
    Compute the Challenge Leverage Score (CLS) and issue a binary recommendation.

    Core formula:
        CLS = P(overturn | x) * delta_WE - C_s(i, d, r)

    Where:
        P(overturn | x) : probability the call is overturned
        delta_WE        : win expectancy gain if the call is overturned
        C_s             : opportunity cost of spending the challenge now

    Decision rule:
        CLS > 0  ->  challenge  (expected value exceeds opportunity cost)
        CLS <= 0 ->  do not challenge

    Parameters
    ----------
    state     : GameState
    ctx       : ChallengeContext -- pitch-level features
    call_type : str -- 'called_strike' or 'called_ball'
    we_table  : pd.DataFrame or None -- empirical WE table. Default None.

    Returns
    -------
    dict with keys:
        p_overturn               : estimated overturn probability
        we_if_call_stands        : WE if no overturn
        we_if_overturned         : WE if overturned
        delta_we                 : WE gain from overturn (can be negative)
        save_cost                : opportunity cost of spending the challenge
        challenge_leverage_score : CLS value
        challenge_recommendation : 1.0 = challenge, 0.0 = do not challenge
    """
    # step 1: estimate probability of overturn from pitch context
    p_overturn = estimate_overturn_probability(ctx)

    # step 2: compute the game state under both possible outcomes
    s_stand    = state_if_call_stands(state=state, call_type=call_type)
    s_overturn = state_after_overturn(state=state, call_type=call_type)

    # step 3: estimate WE in each resulting state
    we_stand    = estimate_win_expectancy(s_stand,    we_table=we_table)
    we_overturn = estimate_win_expectancy(s_overturn, we_table=we_table)
    delta_we    = we_overturn - we_stand

    # step 4: estimate the opportunity cost of using the challenge now
    save_cost = challenge_conservation_cost(state)

    # step 5: apply the core CLS formula
    cls = p_overturn * delta_we - save_cost

    return {
        "p_overturn":               p_overturn,
        "we_if_call_stands":        we_stand,
        "we_if_overturned":         we_overturn,
        "delta_we":                 delta_we,
        "save_cost":                save_cost,
        "challenge_leverage_score": cls,
        "challenge_recommendation": float(cls > 0.0),  # 1.0 = challenge, 0.0 = do not
    }


def encode_base_state(df: pd.DataFrame) -> pd.Series:
    """
    Encode the three runner booleans into a single string key.

    "000" = bases empty
    "100" = runner on first only
    "010" = runner on second only
    "001" = runner on third only
    "110" = first and second
    "101" = first and third
    "011" = second and third
    "111" = bases loaded

    Used when building and looking up the WE table.
    """
    return (
        df["runner_on_1st"].astype(int).astype(str)
        + df["runner_on_2nd"].astype(int).astype(str)
        + df["runner_on_3rd"].astype(int).astype(str)
    )


def build_we_table(
    df: pd.DataFrame,
    prior_alpha: float = 2,   # must match WE_PRIOR_ALPHA in clsBayesian.py
    prior_beta: float = 2,    # must match WE_PRIOR_BETA  in clsBayesian.py
    save_csv: bool = False,
) -> pd.DataFrame:
    """
    Build an empirical Win Expectancy lookup table from Statcast data.

    Uses bat_win_exp directly from Statcast -- the batting team's WE before
    each pitch as calculated by MLB. This replaces the previous cumsum
    reconstruction from delta_home_win_exp which was incorrect because
    called_pitches only contains called strikes and balls, missing the
    large WE swings from hits, outs, and other pitch outcomes.

    Groups by full game state (inning, score_diff_batting_team, outs, balls,
    strikes, base_state) and applies Beta-Binomial shrinkage to pull sparse
    cells toward 0.5.

    Parameters
    ----------
    df         : pd.DataFrame -- output of build_dataset() from statCastPull.py.
                 Must contain bat_win_exp, inning, score_diff_batting_team,
                 outs, balls, strikes, runner_on_1st, runner_on_2nd, runner_on_3rd.
    prior_alpha: float -- Beta prior alpha. Default 2.
    prior_beta : float -- Beta prior beta. Default 2.
    save_csv   : bool  -- save to data/win_expectancy_table.csv. Default False.

    Returns
    -------
    pd.DataFrame
        WE table keyed on (inning, inning_topbot, score_diff_batting_team,
        outs, balls, strikes, base_state) with we_estimate column.
    """
    steps = [
        "Encoding base state",
        "Grouping by game state",
        "Applying shrinkage",
    ]

    with tqdm(total=len(steps), desc="Building WE table", unit="step") as pbar:

        df = df.copy()

        # encode runner configuration as a 3-character string key
        df["base_state"] = encode_base_state(df)
        pbar.set_postfix_str(steps[0]); pbar.update(1)

        # group by full game state and compute observation count and mean WE.
        # bat_win_exp is the batting team's WE before each pitch directly from
        # Statcast -- no reconstruction needed.
        key_cols = [
            "inning",
            "inning_topbot",
            "score_diff_batting_team",
            "outs",
            "balls",
            "strikes",
            "base_state",
        ]
        grouped = (
            df.groupby(key_cols)["bat_win_exp"]
            .agg(n_obs="count", raw_we_mean="mean")
            .reset_index()
        )
        pbar.set_postfix_str(steps[1]); pbar.update(1)

        # apply Beta-Binomial shrinkage.
        # states with many observations are barely affected by the prior;
        # states with few observations are pulled toward 0.5.
        # Using n_obs * raw_we_mean as pseudo-wins is a valid approximation:
        # more observations tighten the posterior regardless of whether
        # observations are strictly binary. Validated against Tango within
        # 0.012 for all dense states (n > 400).
        grouped["we_estimate"] = (
            (grouped["n_obs"] * grouped["raw_we_mean"] + prior_alpha)
            / (grouped["n_obs"] + prior_alpha + prior_beta)
        )
        pbar.set_postfix_str(steps[2]); pbar.update(1)

    print(f"\nWE table built: {len(grouped):,} unique game states")
    print(
        f"  Observations per state -- "
        f"median: {grouped['n_obs'].median():.0f}, "
        f"min: {grouped['n_obs'].min()}, "
        f"max: {grouped['n_obs'].max():,}"
    )

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "win_expectancy_table.csv"
        grouped.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")

    return grouped


def state_after_overturn(state: GameState, call_type: str) -> GameState:
    """
    Return the game state if the challenged call is overturned.

    call_type options
    -----------------
    'called_strike' : umpire called a strike that was actually a ball.
                      Overturn adds a ball to the count; if this is ball
                      four it triggers a walk via apply_walk().
    'called_ball'   : umpire called a ball that was actually a strike.
                      Overturn adds a strike to the count; if this is
                      strike three it triggers a strikeout via apply_strikeout(),
                      which handles the inning transition if it is the third out.
    """
    # NOTE: challenges_remaining is not modified here.
    # The caller is responsible for decrementing it before any subsequent
    # CLS evaluation. A successful overturn restores the challenge per MLB
    # rules; that logic belongs in the calling layer, not in state transitions.
    if call_type not in {"called_strike", "called_ball"}:
        raise ValueError("call_type must be 'called_strike' or 'called_ball'")

    if call_type == "called_strike":
        # strike overturned -> now a ball
        # if ball count was already 3, this is ball four -> walk
        return apply_walk(state) if state.balls == 3 else replace(state, balls=state.balls + 1)
    else:
        # ball overturned -> now a strike
        # if strike count was already 2, this is strike three -> strikeout
        return apply_strikeout(state) if state.strikes == 2 else replace(state, strikes=state.strikes + 1)