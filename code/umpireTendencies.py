# Umpire tendency model for the challengeLeverageScore tool.
# Estimates each umpire's edge-call tendencies controlling for batter
# handedness, pitcher handedness, pitch type, and batter height bin.
# Chris Hamm
# 2026-04-05

# umpireTendencies.py - Function Reference
#
# -----------------------------------------------------------------------------
# engineer_tendency_features(df)
#
#   Adds derived columns needed for both the simple shrinkage model and
#   the logistic regression model.
#
#   Arguments
#   ---------
#   df : pd.DataFrame
#       called_pitches_with_umpires — output of join_umpires() from
#       umpirePull.py, which must itself have been produced by
#       build_dataset() from statCastPull.py so that is_called_strike
#       is present. Must contain: is_called_strike, zone,
#       miss_distance_inches, nearest_edge_distance_inches, plate_x,
#       plate_z, sz_top, sz_bot, batter_hand, pitcher_hand,
#       pitch_type, umpire_id.

#   Returns
#   -------
#   pd.DataFrame
#       Input DataFrame with these columns appended:
#
#       true_strike : int (0 or 1)
#           1 if the pitch was in the strike zone (zone 1-9).
#           0 if the pitch was outside the zone (zone 11-14).
#           Used as ground truth for determining missed calls.
#
#       is_miss : int (0 or 1)
#           1 if the umpire's call disagreed with the true zone location.
#           Called strike outside zone = miss. Called ball inside zone = miss.
#           Used as the outcome variable for the simple shrinkage model.
#
#       miss_direction : str
#           Direction of the miss relative to the zone:
#               "inside"  -- pitch was inside to the batter
#               "outside" -- pitch was outside to the batter
#               "high"    -- pitch was above sz_top
#               "low"     -- pitch was below sz_bot
#               "none"    -- pitch was in the zone (no miss direction)
#           Accounts for batter handedness so "inside" always means
#           toward the batter regardless of L/R stance.
#
#       miss_favor : str
#           Who the miss favored:
#               "pitcher" -- called strike on a ball (helps pitcher)
#               "batter"  -- called ball on a strike (helps batter)
#               "none"    -- correct call
#
#       pitch_side : str
#           Whether the pitch was on the arm side or glove side of the
#           pitcher, accounting for pitcher handedness. Used in regression.
#               "arm"    -- pitch on pitcher's arm side
#               "glove"  -- pitch on pitcher's glove side
#               "middle" -- pitch near center
#
#       height_bin : str
#           Batter height category derived from effective zone height
#           (sz_top - sz_bot). Captures batter height effects on umpire
#           tendencies -- tall batters have lower strike zones and may
#           receive systematically different edge-call treatment.
#               "short"   -- sz_top - sz_bot < 1.8 ft (~54 inches)
#               "average" -- sz_top - sz_bot between 1.8 and 2.0 ft
#               "tall"    -- sz_top - sz_bot > 2.0 ft (~60+ inches)
#           Used as a grouping dimension in the simple shrinkage model
#           and as a predictor in the regression model. Also used in
#           the Bayesian hierarchical umpire lookup in clsBayesian.py.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# build_simple_tendency_model(df, prior_alpha, prior_beta, save_csv)
#
#   Builds a simple Beta-Binomial shrinkage model of umpire miss rates,
#   grouped by umpire, batter handedness, pitcher handedness, pitch type,
#   miss direction, miss favor, Statcast zone, and height bin.
#
#   Arguments
#   ---------
#   df : pd.DataFrame
#       Output of engineer_tendency_features(). Must contain umpire_id,
#       batter_hand, pitcher_hand, pitch_type, zone, miss_direction,
#       miss_favor, height_bin, is_miss.
#   prior_alpha : float
#       Alpha parameter of the Beta prior. Default 2.
#   prior_beta : float
#       Beta parameter of the Beta prior. Default 20.
#       With alpha=2, beta=20, the prior miss rate is 2/22 = ~9%.
#   save_csv : bool
#       If True, saves to data/umpire_tendency_simple.csv. Default False.
#
#   Returns
#   -------
#   pd.DataFrame
#       One row per (umpire, batter_hand, pitcher_hand, pitch_type,
#       zone, miss_direction, miss_favor, height_bin) combination.
#
#   Notes
#   -----
#   - Adding height_bin increases grouping cells by ~3x compared to the
#     model without height. Most additional cells will be sparse and
#     will be shrunk toward the prior.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# build_regression_tendency_model(df, edge_threshold_inches, save_csv)
#
#   Fits a logistic regression model of umpire miss probability with
#   umpire random effects, controlling for miss distance, miss direction,
#   batter handedness, pitcher handedness, pitch type, and height bin.
#
#   Model form:
#       logit(P(miss)) = beta_0
#                      + beta_dist   * miss_distance_inches
#                      + beta_dir    * miss_direction (dummies)
#                      + beta_bhand  * batter_hand
#                      + beta_phand  * pitcher_hand
#                      + beta_ptype  * pitch_type (dummies)
#                      + beta_height * height_bin (dummies)
#                      + alpha_umpire (random effect per umpire)
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# get_umpire_miss_propensity(umpire_id, tendency_model, model_type)
#
#   Look up a single umpire's shrinkage-adjusted aggregate miss propensity.
#   For context-specific Bayesian lookup use
#   get_contextual_umpire_posterior_params() in clsBayesian.py.
#
#   Arguments
#   ---------
#   umpire_id      : int
#   tendency_model : pd.DataFrame
#   model_type     : str -- "simple" or "regression". Default "simple".
#
#   Returns
#   -------
#   float -- umpire miss propensity on a 0-1 scale.
# -----------------------------------------------------------------------------

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression

DATA_DIR = Path("../data")

# Beta prior hyperparameters for the simple shrinkage model.
# Asymmetric: prior miss rate = alpha / (alpha + beta) = 2/22 = ~9%.
# This reflects that most edge calls are correct.
PRIOR_ALPHA = 2
PRIOR_BETA  = 20

# Pitches within this distance of the zone edge are considered "edge pitches"
# for the regression model. Pitches far outside are obvious misses and not
# informative about umpire-specific tendencies.
EDGE_THRESHOLD_INCHES = 3.0

# Minimum number of called pitches for an umpire to be included in rankings
# and figure selection. Umpires below this threshold have insufficient data
# for stable miss rate estimates even with shrinkage. Used in the notebook
# for Table 2, fig6, and fig4 umpire selection. Does NOT gate CLS calculation
# -- thin-sample umpires still receive a propensity value via shrinkage.
MIN_UMPIRE_PITCH_THRESHOLD = 1000

# Batter height bin thresholds in feet, derived from effective zone height
# (sz_top - sz_bot). Used to capture systematic umpire tendencies that
# vary with batter height. These thresholds bin roughly into the bottom
# third, middle third, and top third of observed zone heights.
HEIGHT_BIN_SHORT_MAX = 1.8    # below this = "short" batter
HEIGHT_BIN_TALL_MIN  = 2.0    # above this = "tall" batter
                               # between thresholds = "average"

# Statcast zone definitions
# Zones 1-9: inside the strike zone
# Zones 11-14: outside the strike zone
# Zone 5 is the center of the zone
IN_ZONE  = {1, 2, 3, 4, 5, 6, 7, 8, 9}
OUT_ZONE = {11, 12, 13, 14}


def engineer_tendency_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived columns needed for both the simple and regression
    tendency models.

    Derived columns
    ---------------
    true_strike : int (0 or 1)
        Ground truth based on Statcast zone. 1 = in zone (zones 1-9),
        0 = outside zone (zones 11-14). Pitches with zone values outside
        these sets are dropped.

    is_miss : int (0 or 1)
        1 if the umpire's call disagreed with the true zone location.
        Called strike on a ball (zone 11-14) = miss.
        Called ball on a strike (zone 1-9) = miss.

    miss_favor : str
        Who the miss favored:
            "pitcher" -- called strike on a ball outside the zone
            "batter"  -- called ball on a strike inside the zone
            "none"    -- correct call

    miss_direction : str
        Directional location of the pitch relative to the zone, accounting
        for batter handedness so "inside" always means toward the batter:
            "inside"  -- toward the batter
            "outside" -- away from the batter
            "high"    -- above sz_top
            "low"     -- below sz_bot
            "none"    -- pitch was in the zone

    pitch_side : str
        Whether the pitch was on the arm or glove side of the pitcher,
        accounting for pitcher handedness:
            "arm"    -- pitch on pitcher's arm side
            "glove"  -- pitch on pitcher's glove side
            "middle" -- pitch near center

    height_bin : str
        Batter height category derived from effective zone height
        (sz_top - sz_bot). Taller batters have larger sz_top - sz_bot
        values because their zone extends higher.
            "short"   -- sz_top - sz_bot < 1.8 ft
            "average" -- sz_top - sz_bot between 1.8 and 2.0 ft
            "tall"    -- sz_top - sz_bot > 2.0 ft
        Used as a grouping dimension in the simple shrinkage model and
        in the Bayesian hierarchical umpire lookup in clsBayesian.py
        to capture tendencies like CB Bucknor missing low pitches to
        tall batters.

    Parameters
    ----------
    df : pd.DataFrame
        called_pitches_with_umpires from umpirePull.join_umpires().

    Returns
    -------
    pd.DataFrame
        Input DataFrame with derived columns appended. Rows with zone
        values outside {1-9, 11-14} are dropped.
    """
    df = df.copy()

    # drop rows with unrecognized zone values (zone 0, NaN, etc.)
    valid_zones = IN_ZONE | OUT_ZONE
    before = len(df)
    df = df[df["zone"].isin(valid_zones)].copy()
    dropped = before - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped:,} rows with unrecognized zone values")

    # ground truth: was the pitch actually in the strike zone?
    df["true_strike"] = df["zone"].isin(IN_ZONE).astype(int)

    # did the umpire get it wrong?
    df["is_miss"] = (df["is_called_strike"] != df["true_strike"]).astype(int)

    # who did the miss favor?
    conditions = [
        (df["is_called_strike"] == 1) & (df["true_strike"] == 0),  # pitcher favored
        (df["is_called_strike"] == 0) & (df["true_strike"] == 1),  # batter favored
    ]
    df["miss_favor"] = np.select(conditions, ["pitcher", "batter"], default="none")

    # miss direction relative to the zone, accounting for batter handedness
    plate_half_width_ft = 17 / 24

    gap_x = np.abs(df["plate_x"]) - plate_half_width_ft
    gap_z_high = df["plate_z"] - df["sz_top"]   # positive = above zone
    gap_z_low  = df["sz_bot"] - df["plate_z"]   # positive = below zone

    # inside/outside relative to batter handedness
    # RHB: negative plate_x is inside; LHB: positive plate_x is inside
    inside_x_rh = df["plate_x"] < -plate_half_width_ft
    inside_x_lh = df["plate_x"] >  plate_half_width_ft
    is_inside = np.where(df["batter_hand"] == "R", inside_x_rh, inside_x_lh)
    is_outside = (~pd.Series(is_inside, index=df.index)) & (gap_x > 0)

    # For pitches that breach both a horizontal and vertical boundary
    # (true corner misses), assign the direction of the dominant (larger) gap.
    # The old sequential-overwrite approach implicitly gave "inside" the highest
    # priority with no justification.
    gap_x_abs  = gap_x                               # already = abs(plate_x) - half_width
    gap_z_abs  = np.maximum(gap_z_high, gap_z_low)   # positive = outside zone vertically

    is_high    = pd.Series(gap_z_high > 0, index=df.index)
    is_low     = pd.Series(gap_z_low  > 0, index=df.index)
    is_out_ser = pd.Series(is_outside,     index=df.index)
    is_in_ser  = pd.Series(is_inside,      index=df.index)

    # vertical gap dominates when it is >= horizontal gap
    vert_dominates = pd.Series(gap_z_abs >= gap_x_abs, index=df.index)

    miss_dir = pd.Series("none", index=df.index)

    # purely horizontal misses
    miss_dir[is_out_ser & ~is_high & ~is_low] = "outside"
    miss_dir[is_in_ser  & ~is_high & ~is_low] = "inside"

    # purely vertical misses
    miss_dir[is_high & ~is_out_ser & ~is_in_ser] = "high"
    miss_dir[is_low  & ~is_out_ser & ~is_in_ser] = "low"

    # corner pitches: dominant gap wins
    miss_dir[is_high & (is_out_ser | is_in_ser) &  vert_dominates] = "high"
    miss_dir[is_low  & (is_out_ser | is_in_ser) &  vert_dominates] = "low"
    miss_dir[is_out_ser & (is_high | is_low) & ~vert_dominates]    = "outside"
    miss_dir[is_in_ser  & (is_high | is_low) & ~vert_dominates]    = "inside"

    df["miss_direction"] = miss_dir

    # pitch side relative to pitcher handedness
    middle_threshold = plate_half_width_ft / 2
    arm_side_rh   = df["plate_x"] < -middle_threshold  # negative plate_x = third-base side = RHP arm side
    arm_side_lh   = df["plate_x"] >  middle_threshold  # positive plate_x = first-base side = LHP arm side
    glove_side_rh = df["plate_x"] >  middle_threshold  # positive plate_x = first-base side = RHP glove side
    glove_side_lh = df["plate_x"] < -middle_threshold  # negative plate_x = third-base side = LHP glove side
    is_arm = np.where(df["pitcher_hand"] == "R", arm_side_rh,   arm_side_lh)
    is_glv = np.where(df["pitcher_hand"] == "R", glove_side_rh, glove_side_lh)

    pitch_side = pd.Series("middle", index=df.index)
    pitch_side[pd.Series(is_arm, index=df.index)] = "arm"
    pitch_side[pd.Series(is_glv, index=df.index)] = "glove"
    df["pitch_side"] = pitch_side

    # height_bin: batter height category from effective zone height.
    # sz_top - sz_bot approximates the batter's stance height. Taller
    # batters have larger values because their zone extends higher.
    # Binning into three categories captures systematic umpire tendencies
    # (e.g. CB Bucknor missing low pitches to tall batters) while keeping
    # cell counts manageable for the shrinkage model.
    zone_height = df["sz_top"] - df["sz_bot"]
    height_bin = pd.Series("average", index=df.index)
    height_bin[zone_height < HEIGHT_BIN_SHORT_MAX] = "short"
    height_bin[zone_height > HEIGHT_BIN_TALL_MIN]  = "tall"
    df["height_bin"] = height_bin

    # filter to umpires with >= MIN_UMPIRE_PITCH_THRESHOLD total called pitches
    # applied here so all downstream models (simple, regression, Bayesian)
    # and displays inherit the same qualified umpire set
    qualified_ids = (
        df.groupby("umpire_id")["is_miss"]
        .count()
        .loc[lambda s: s >= MIN_UMPIRE_PITCH_THRESHOLD]
        .index
    )
    before_umps = df["umpire_id"].nunique()
    df = df[df["umpire_id"].isin(qualified_ids)]
    after_umps = df["umpire_id"].nunique()
    print(f"  Umpire filter: {before_umps:,} -> {after_umps:,} umpires with >= {MIN_UMPIRE_PITCH_THRESHOLD} called pitches")

    return df


def build_simple_tendency_model(
    df: pd.DataFrame,
    prior_alpha: float = PRIOR_ALPHA,
    prior_beta: float = PRIOR_BETA,
    save_csv: bool = False,
) -> pd.DataFrame:
    """
    Build a Beta-Binomial shrinkage model of umpire miss rates.

    Groups pitches by umpire, batter handedness, pitcher handedness,
    pitch type, Statcast zone, miss direction, miss favor, and height bin,
    then applies Beta-Binomial shrinkage to estimate miss rates.

    Adding height_bin enables the Bayesian model in clsBayesian.py to look
    up context-specific posterior parameters for situations like CB Bucknor
    calling low pitches to tall batters -- even if the specific cell has
    only a handful of observations, the Beta posterior will be appropriately
    wide and the prior will provide sensible regularization.

    Parameters
    ----------
    df : pd.DataFrame
        Output of engineer_tendency_features().
    prior_alpha : float
        Alpha parameter of the Beta prior. Default 2.
    prior_beta : float
        Beta parameter of the Beta prior. Default 20.
    save_csv : bool
        If True, saves to data/umpire_tendency_simple.csv. Default False.

    Returns
    -------
    pd.DataFrame
        One row per grouping cell with columns:
            umpire_id, umpire_name, batter_hand, pitcher_hand,
            pitch_type, zone, miss_direction, miss_favor, height_bin,
            n_pitches, n_misses, raw_miss_rate, miss_rate_estimate
    """
    key_cols = [
        "umpire_id", "umpire_name",
        "batter_hand", "pitcher_hand",
        "pitch_type", "zone",
        "miss_direction", "miss_favor",
        "height_bin",      # captures height-specific umpire tendencies
    ]

    # aggregate miss counts per grouping cell
    grouped = (
        df.groupby(key_cols)["is_miss"]
        .agg(n_pitches="count", n_misses="sum")
        .reset_index()
    )

    grouped["raw_miss_rate"] = grouped["n_misses"] / grouped["n_pitches"]

    # Beta-Binomial shrinkage:
    # estimate = (n_misses + alpha) / (n_pitches + alpha + beta)
    # cells with few observations are pulled toward prior_alpha / (prior_alpha + prior_beta)
    grouped["miss_rate_estimate"] = (
        (grouped["n_misses"] + prior_alpha)
        / (grouped["n_pitches"] + prior_alpha + prior_beta)
    )

    print(f"Simple tendency model: {len(grouped):,} grouping cells")
    print(
        f"  Prior miss rate: {prior_alpha / (prior_alpha + prior_beta):.1%}  "
        f"(alpha={prior_alpha}, beta={prior_beta})"
    )
    print(
        f"  Cells with n < 10: "
        f"{(grouped['n_pitches'] < 10).sum():,} (heavily shrunk toward prior)"
    )
    print(
        f"  Height bins: "
        f"{grouped['height_bin'].value_counts().to_dict()}"
    )

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "umpire_tendency_simple.csv"
        grouped.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")

    return grouped


def build_regression_tendency_model(
    df: pd.DataFrame,
    edge_threshold_inches: float = EDGE_THRESHOLD_INCHES,
    save_csv: bool = False,
) -> tuple:
    """
    Fit a logistic regression model of umpire miss probability with
    umpire fixed effects (regularized to approximate random effects).

    Filters to edge pitches only (miss_distance_inches <= threshold).

    Model predictors
    ----------------
    - miss_distance_inches : continuous
    - miss_direction       : dummies (inside, outside, high, low)
    - batter_hand          : L or R
    - pitcher_hand         : L or R
    - pitch_side           : arm, glove, or middle
    - pitch_type           : dummies (FF, SL, CU, CH, etc.)
    - height_bin           : dummies (short, average, tall)
    - umpire_id            : fixed effect per umpire (L2 regularized)

    Parameters
    ----------
    df : pd.DataFrame
        Output of engineer_tendency_features().
    edge_threshold_inches : float
        Default 3.0 inches.
    save_csv : bool
        Default False.

    Returns
    -------
    tuple of (LogisticRegression, pd.DataFrame)
        model  : fitted sklearn LogisticRegression
        df_ump : umpire effects with columns:
                     umpire_id, umpire_name, n_pitches, n_misses,
                     raw_miss_rate, regression_effect
    """
    # filter to edge pitches only
    # nearest_edge_distance_inches is signed: positive = outside, negative = inside.
    # abs() captures pitches near the boundary from both sides. miss_distance_inches
    # collapses every in-zone pitch to 0 and cannot distinguish corner pitches from
    # heart-of-the-plate pitches, so it must not be used here.
    edge = df[df["nearest_edge_distance_inches"].abs() <= edge_threshold_inches].copy()
    print(
        f"Edge pitches (within ±{edge_threshold_inches} in of zone boundary): "
        f"{len(edge):,}"
    )

    # drop rows with missing values in any predictor
    predictors = [
        "miss_distance_inches", "miss_direction", "batter_hand",
        "pitcher_hand", "pitch_side", "pitch_type", "height_bin", "umpire_id",
    ]
    edge = edge.dropna(subset=predictors + ["is_miss"])
    edge["umpire_id"] = edge["umpire_id"].astype(int)  # NaN rows just dropped; cast to int so get_dummies produces umpire_id_427339 not umpire_id_427339.0
    print(f"After dropping nulls: {len(edge):,} pitches")

    # encode categorical predictors as dummies
    # drop_first avoids perfect multicollinearity
    X = pd.get_dummies(
        edge[predictors],
        columns=["miss_direction", "batter_hand", "pitcher_hand",
                 "pitch_side", "pitch_type", "height_bin", "umpire_id"],
        drop_first=True,
    )
    y = edge["is_miss"].values

    # fit logistic regression with L2 regularization.
    # C=0.1 provides moderate shrinkage on umpire effects.
    model = LogisticRegression(
        penalty="l2",
        C=0.1,
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X, y)

    print(f"Model fitted. Coefficients: {len(model.coef_[0]):,}")

    # extract umpire-level effects from the coefficient vector
    umpire_cols = [c for c in X.columns if c.startswith("umpire_id_")]
    coef_series = pd.Series(model.coef_[0], index=X.columns)
    umpire_effects = coef_series[umpire_cols].reset_index()
    umpire_effects.columns = ["feature", "regression_effect"]
    umpire_effects["umpire_id"] = (
        umpire_effects["feature"]
        .str.replace("umpire_id_", "", regex=False)
        .astype(int)
    )

    # join umpire names and summary stats
    umpire_summary = (
        edge.groupby(["umpire_id", "umpire_name"])["is_miss"]
        .agg(n_pitches="count", n_misses="sum")
        .reset_index()
    )
    umpire_summary["raw_miss_rate"] = (
        umpire_summary["n_misses"] / umpire_summary["n_pitches"]
    )

    df_ump = umpire_summary.merge(
        umpire_effects[["umpire_id", "regression_effect"]],
        on="umpire_id",
        how="left",
    )

    # the reference umpire (dropped by get_dummies) has effect 0 by definition
    df_ump["regression_effect"] = df_ump["regression_effect"].fillna(0.0)

    print(f"\nUmpire effects estimated for {len(df_ump):,} umpires")
    print(
        f"  Effect range: "
        f"{df_ump['regression_effect'].min():.3f} to "
        f"{df_ump['regression_effect'].max():.3f}"
    )

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_DIR / "umpire_tendency_regression.csv"
        df_ump.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")

    return model, df_ump


def get_umpire_miss_propensity(
    umpire_id: int,
    tendency_model: pd.DataFrame,
    model_type: str = "simple",
) -> float:
    """
    Look up a single umpire's shrinkage-adjusted aggregate miss propensity
    for use as umpire_miss_propensity in ChallengeContext.

    Returns the weighted mean miss_rate_estimate across all grouping cells
    for this umpire (simple model) or the logistic-converted regression
    effect (regression model).

    For context-specific Bayesian lookup (umpire × miss_direction ×
    batter_hand × pitcher_hand × height_bin with hierarchical fallback),
    use get_contextual_umpire_posterior_params() in clsBayesian.py.

    Parameters
    ----------
    umpire_id      : int
    tendency_model : pd.DataFrame
        Output of build_simple_tendency_model() or df_ump from
        build_regression_tendency_model().
    model_type     : str -- "simple" or "regression". Default "simple".

    Returns
    -------
    float
        Umpire miss propensity on a 0-1 scale. Returns league mean if
        umpire is not found.
    """
    ump_rows = tendency_model[tendency_model["umpire_id"] == umpire_id]

    if len(ump_rows) > 0:
        total_pitches = int(ump_rows["n_pitches"].sum())
        if total_pitches < MIN_UMPIRE_PITCH_THRESHOLD:
            print(
                f"  Warning: umpire {umpire_id} has only {total_pitches:,} pitches "
                f"(threshold: {MIN_UMPIRE_PITCH_THRESHOLD:,}). "
                f"Propensity estimate may be unstable -- shrinkage applied."
            )

    if len(ump_rows) == 0:
        # umpire not in model -- return league mean miss rate
        if model_type == "simple":
            league_mean = tendency_model["miss_rate_estimate"].mean()
        else:
            league_mean = tendency_model["raw_miss_rate"].mean()
        print(f"  Warning: umpire {umpire_id} not found in model. Using league mean {league_mean:.3f}")
        return float(league_mean)

    if model_type == "simple":
        # weighted mean across all grouping cells for this umpire
        # weight by n_pitches so high-volume cells dominate
        weighted = np.average(
            ump_rows["miss_rate_estimate"],
            weights=ump_rows["n_pitches"],
        )
        return float(weighted)

    else:
        # regression model: convert effect to probability
        # positive effect = more likely to miss than league average
        effect = float(ump_rows["regression_effect"].iloc[0])
        league_logit = np.log(
            tendency_model["raw_miss_rate"].mean()
            / (1 - tendency_model["raw_miss_rate"].mean())
        )
        return float(1 / (1 + np.exp(-(league_logit + effect))))