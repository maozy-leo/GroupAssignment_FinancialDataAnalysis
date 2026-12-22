"""Linear, panel and treatment-effect estimators over supplied observations."""

import numpy as np
import pandas as pd


def linear_regression(
    outcome: pd.Series,
    predictors: pd.DataFrame,
    fixed_effects: pd.DataFrame | None = None,
    clusters: pd.Series | None = None,
) -> pd.DataFrame:
    """Estimate OLS with optional entity and date indicators and robust errors.

    Args:
        outcome: Numeric response [rows].
        predictors: Named regressors [rows, variables], no constant.
        fixed_effects: Aligned categorical identifiers [rows, dimensions].
        clusters: Optional aligned group labels [rows] for clustered errors.

    Returns:
        Coefficients, robust errors and two-sided p-values [terms, fields].
    """
    import statsmodels.api as sm

    if not predictors.index.equals(outcome.index) or not predictors.columns.is_unique:
        raise ValueError("predictors 应与 outcome 对齐且列名唯一")
    design = predictors.astype(float)
    if fixed_effects is not None:
        if not fixed_effects.index.equals(outcome.index) or fixed_effects.isna().any().any():
            raise ValueError("fixed_effects 应与 outcome 对齐且非空")
        indicators = pd.get_dummies(
            fixed_effects.astype(str),
            drop_first=True,
            dtype=float,
        )
        design = pd.concat([design, indicators], axis=1)
    design = sm.add_constant(design, has_constant="add")
    if not np.isfinite(design).all().all() or not np.isfinite(outcome.to_numpy(dtype=float)).all():
        raise ValueError("回归样本必须全部为有限数值")
    if len(design) <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("样本不足或设计矩阵不满秩，无法识别回归系数")

    model = sm.OLS(outcome.astype(float), design)
    if clusters is None:
        fit = model.fit(cov_type="HC1")
    else:
        aligned = clusters.index.equals(outcome.index)
        if not aligned or clusters.isna().any() or clusters.nunique() < 2:
            raise ValueError("clusters 需与 outcome 对齐、无缺失且至少包含两组")
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": clusters})
    return pd.DataFrame(
        {
            "coefficient": fit.params,
            "std_error": fit.bse,
            "p_value": fit.pvalues,
            "n_obs": len(design),
        }
    ).rename_axis("term").reset_index()


def estimate_did(
    panel: pd.DataFrame,
    outcome: str = "outcome",
    treated: str = "treated",
    post: str = "post",
) -> pd.DataFrame:
    """Estimate the two-by-two difference-in-differences interaction with HC1 errors.

    Args:
        panel: Observations [rows, fields] covering all four treatment/time cells.
        outcome: Numeric dependent variable.
        treated: Binary group membership field.
        post: Binary post-period indicator field.

    Returns:
        One row containing did, std_error, p_value and n_obs. Parallel trends
        require a separate design check before any causal interpretation.
    """
    if len({outcome, treated, post}) != 3 or not {outcome, treated, post} <= set(panel):
        raise ValueError("panel 需要各不相同的 outcome、treated 和 post 字段")
    flags = panel[[treated, post]]
    if not flags.isin([0, 1]).all().all() or len(flags.drop_duplicates()) < 4:
        raise ValueError("treated、post 需为二元变量且覆盖四个分组")
    design = pd.DataFrame(
        {
            "group": panel[treated],
            "period": panel[post],
            "interaction": panel[treated] * panel[post],
        }
    )
    result = linear_regression(panel[outcome], design)
    effect = result.loc[result["term"] == "interaction"].drop(columns="term")
    return effect.rename(columns={"coefficient": "did"}).reset_index(drop=True)


def propensity_match(
    covariates: pd.DataFrame,
    treated: pd.Series,
    caliper: float = 0.05,
) -> pd.DataFrame:
    """Match each treated unit to the nearest control propensity with replacement.

    Args:
        covariates: Numeric pre-treatment features [units, variables].
        treated: Binary membership [units], indexed like covariates.
        caliper: Maximum absolute difference between estimated probabilities.

    Returns:
        Matched unit IDs, estimated propensities and distances [pairs, fields].
        No pair is returned when a treated unit has no suitable control.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if not 0 <= caliper <= 1:
        raise ValueError(f"caliper 应在 [0, 1] 内，收到 {caliper!r}")
    if not covariates.index.equals(treated.index) or not treated.index.is_unique:
        raise ValueError("covariates 和 treated 需要一一对应的唯一索引")
    if not np.isfinite(covariates.to_numpy(dtype=float)).all() or set(treated) != {0, 1}:
        raise ValueError("协变量必须有限且 treated 必须同时包含处理组和对照组")

    standardized = StandardScaler().fit_transform(covariates)
    model = LogisticRegression(max_iter=1000).fit(standardized, treated)
    scores = pd.Series(model.predict_proba(standardized)[:, 1], index=treated.index)
    cases = scores[treated == 1].rename("treated_score").rename_axis("treated_id")
    controls = scores[treated == 0].rename("control_score").rename_axis("control_id")
    pairs = pd.merge_asof(
        cases.sort_values().reset_index(),
        controls.sort_values().reset_index(),
        left_on="treated_score",
        right_on="control_score",
        direction="nearest",
        tolerance=float(caliper),
    ).dropna()
    return pairs.assign(distance=(pairs["treated_score"] - pairs["control_score"]).abs())


def matched_panel_did(panel: pd.DataFrame) -> pd.DataFrame:
    """Estimate weighted treatment × post with stock and trading-date effects.

    Args:
        panel: One design [event-member sessions, fields]. 'symbol' identifies
            the treated stock for clustering, 'member' the observed stock, and
            'date' the actual market date. 'outcome' is a decimal return.
            'treated' and 'post' are binary. 'weight' is a positive row weight.

    Returns:
        One row with the daily DID coefficient, clustered standard error and
        observation and cluster counts.

    Notes:
        The original E study uses K = stocks + dates in its CR1 correction.
        Stocks reused across events share a fixed effect. A row's cluster
        always belongs to its event, even for a reused control.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsmr

    fields = {"symbol", "member", "date", "outcome", "weight", "treated", "post"}
    missing = fields.difference(panel)
    if missing or panel.empty or panel[list(fields)].isna().any().any():
        raise ValueError(f"panel 应完整且非空，缺少列 {sorted(missing)}")
    if "study" in panel and panel["study"].nunique() != 1:
        raise ValueError("panel 每次只能传入一种匹配设计")
    flags = panel[["treated", "post"]]
    if not flags.isin([0, 1]).all().all() or len(flags.drop_duplicates()) != 4:
        raise ValueError("treated、post 应为二元变量且覆盖四个分组")
    if not panel["treated"].eq(panel["symbol"].eq(panel["member"])).all():
        raise ValueError("treated 与事件股、成员股的对应关系不一致")
    if not np.isfinite(panel[["weight", "outcome"]]).all().all() or panel["weight"].le(0).any():
        raise ValueError("outcome 和 weight 必须有限且权重为正")

    stocks, members = pd.factorize(panel["member"])
    sessions, dates = pd.factorize(panel["date"])
    clusters, symbols = pd.factorize(panel["symbol"])
    count = len(panel)
    terms = len(members) + len(dates)
    groups = len(symbols)
    if count <= terms or groups < 2:
        raise ValueError(f"样本不足以估计固定效应或聚类误差，行数 {count}，聚类数 {groups}")

    # Sparse weighted indicators [observations, stocks + dates]. Normalize
    # columns to avoid slow convergence for infrequently observed members.
    scale = np.sqrt(panel["weight"].to_numpy(dtype=float))
    columns = np.column_stack((stocks, len(members) + sessions)).ravel()
    rows = np.arange(count).repeat(2)
    design = csr_matrix((scale.repeat(2), (rows, columns)), shape=(count, terms))
    norms = np.sqrt(np.asarray(design.power(2).sum(axis=0)).ravel())
    design = design.multiply(1 / norms).tocsr()

    def residual(values: pd.Series) -> np.ndarray:
        """Project a regressor or outcome [rows] off both weighted effects."""
        target = scale * values.to_numpy(dtype=float)
        solution, status, *_ = lsmr(
            design,
            target,
            atol=1e-12,
            btol=1e-12,
            maxiter=10000,
        )
        if status not in {0, 1, 2}:
            raise ValueError(f"固定效应投影未收敛，LSMR 状态 {status}")
        return target - design @ solution

    treatment = residual(panel["treated"] * panel["post"])
    outcome = residual(panel["outcome"])
    information = float(treatment @ treatment)
    if information < 1e-12:
        raise ValueError("双重固定效应吸收了处理变量，无法识别 DID")
    effect = float(treatment @ outcome) / information
    scores = np.bincount(clusters, weights=treatment * (outcome - effect * treatment))
    correction = groups / (groups - 1) * (count - 1) / (count - terms)
    error = np.sqrt(correction * (scores @ scores)) / information
    return pd.DataFrame([{
        "did": effect,
        "cluster_se": error,
        "n_obs": count,
        "n_symbols": groups,
    }])
