"""Solução exploratória para o Trabalho LEA: Bandits.

Este script gera as simulações, tabelas e figuras usadas no relatório final:
- Parte 1: inferência após seleção no bandit Gaussiano sob H0.
- Parte 2: comparação de políticas em um bandit Poisson.

Execute com:
    python lea_bandits_solution_exploratorio.py

Os resultados são salvos por padrão em /mnt/data/lea_bandits_exploratorio.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SEED = 20260705
K = 5
SIGMA = 1.0
LAMBDA_TRUE = np.array([18, 20, 21, 23, 27], dtype=float)
OUT_DIR = Path(os.environ.get("LEA_BANDITS_OUT", "/mnt/data/lea_bandits_exploratorio"))
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

POLICIES_PART1 = ["Uniforme", "Greedy", "UCB", "Thompson Sampling"]
POLICIES_PART2 = ["Uniforme", "Greedy", "Thompson Sampling", "UCB", "Epsilon-greedy"]
ORDER_PART2 = ["Uniforme", "Greedy", "Epsilon-greedy", "UCB", "Thompson Sampling"]
POLICY_OFFSETS = {
    "Uniforme": 11,
    "Greedy": 23,
    "UCB": 37,
    "Thompson Sampling": 53,
    "Epsilon-greedy": 71,
}


def argmax_random_tie(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Argmax linha a linha com desempate aleatório."""
    return np.argmax(scores + rng.normal(0, 1e-12, size=scores.shape), axis=1)


# -------------------------------------------------------------------------
# Parte 1: inferência após seleção
# -------------------------------------------------------------------------

def simulate_part1_policy(
    policy: str,
    B: int = 15000,
    T: int = 250,
    sigma: float = SIGMA,
    c_ucb: float = 2.0,
    tau0: float = 10.0,
    seed: int = SEED,
) -> pd.DataFrame:
    """Simula uma política no problema Gaussiano sob H0: mu_1 = ... = mu_5 = 0."""
    rng = np.random.default_rng(seed + 1000 * T + POLICY_OFFSETS[policy])
    rows = np.arange(B)

    # Inicialização com uma observação por braço, evitando braços nunca amostrados.
    n = np.ones((B, K), dtype=np.int64)
    sums = rng.normal(0.0, sigma, size=(B, K))

    for t in range(K + 1, T + 1):
        means = sums / n
        if policy == "Uniforme":
            actions = rng.integers(0, K, size=B)
        elif policy == "Greedy":
            actions = argmax_random_tie(means, rng)
        elif policy == "UCB":
            scores = means + c_ucb * np.sqrt(np.log(t) / n)
            actions = argmax_random_tie(scores, rng)
        elif policy == "Thompson Sampling":
            # Prior N(0, tau0^2), sigma conhecido. Posterior conjugado para mu_a.
            post_var = 1.0 / (1.0 / tau0**2 + n / sigma**2)
            post_mean = post_var * (sums / sigma**2)
            draws = rng.normal(post_mean, np.sqrt(post_var))
            actions = argmax_random_tie(draws, rng)
        else:
            raise ValueError(f"Política desconhecida: {policy}")

        rewards = rng.normal(0.0, sigma, size=B)
        n[rows, actions] += 1
        sums[rows, actions] += rewards

    means = sums / n
    selected = argmax_random_tie(means, rng)
    selected_mean = means[rows, selected]
    selected_n = n[rows, selected]
    selected_width = 2 * 1.96 * sigma / np.sqrt(selected_n)
    ci_low = selected_mean - 1.96 * sigma / np.sqrt(selected_n)
    ci_high = selected_mean + 1.96 * sigma / np.sqrt(selected_n)
    cover = (ci_low <= 0.0) & (0.0 <= ci_high)

    # Comparador: intervalo usual para o braço 1, sem selecionar pelo máximo final.
    # Ainda há alocação adaptativa, mas não há escolha do maior estimador no final.
    mean_arm1 = means[:, 0]
    n_arm1 = n[:, 0]
    ci1_low = mean_arm1 - 1.96 * sigma / np.sqrt(n_arm1)
    ci1_high = mean_arm1 + 1.96 * sigma / np.sqrt(n_arm1)
    cover_arm1 = (ci1_low <= 0.0) & (0.0 <= ci1_high)

    df = pd.DataFrame(
        {
            "politica": policy,
            "T": T,
            "braco_selecionado": selected + 1,
            "media_selecionada": selected_mean,
            "n_selecionado": selected_n,
            "largura_ic": selected_width,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "cobriu_0": cover,
            "media_braco_1": mean_arm1,
            "n_braco_1": n_arm1,
            "cobriu_0_braco_1": cover_arm1,
        }
    )
    for a in range(K):
        df[f"n_{a + 1}"] = n[:, a]
        df[f"media_{a + 1}"] = means[:, a]
    return df


def summarize_part1(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["politica", "T"])
        .agg(
            cobertura_pos_selecao=("cobriu_0", "mean"),
            cobertura_braco_1=("cobriu_0_braco_1", "mean"),
            media_vencedora=("media_selecionada", "mean"),
            dp_media_vencedora=("media_selecionada", "std"),
            q05_media_vencedora=("media_selecionada", lambda x: np.quantile(x, 0.05)),
            mediana_media_vencedora=("media_selecionada", "median"),
            q95_media_vencedora=("media_selecionada", lambda x: np.quantile(x, 0.95)),
            n_vencedor_medio=("n_selecionado", "mean"),
            n_vencedor_mediano=("n_selecionado", "median"),
            largura_ic_media=("largura_ic", "mean"),
            prob_ic_exclui_0=("cobriu_0", lambda x: 1 - np.mean(x)),
        )
        .reset_index()
    )
    out["ep_cobertura"] = np.sqrt(out["cobertura_pos_selecao"] * (1 - out["cobertura_pos_selecao"]) / df.groupby(["politica", "T"]).size().values)
    return out


def part1_bin_summary(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for policy, g in df.groupby("politica"):
        # Tenta quartis; se houver empates demais, usa faixas fixas sobre os quantis únicos.
        q = g["n_selecionado"].quantile([0, .25, .5, .75, 1]).to_numpy()
        q = np.unique(np.round(q).astype(int))
        if len(q) < 3:
            bins = np.linspace(g["n_selecionado"].min(), g["n_selecionado"].max(), 5)
        else:
            bins = q
        cats = pd.cut(g["n_selecionado"], bins=bins, include_lowest=True, duplicates="drop")
        temp = g.assign(faixa_n=cats)
        for interval, h in temp.groupby("faixa_n", observed=True):
            records.append(
                {
                    "politica": policy,
                    "faixa_n_vencedor": str(interval),
                    "n_experimentos": len(h),
                    "n_medio": h["n_selecionado"].mean(),
                    "media_vencedora_media": h["media_selecionada"].mean(),
                    "largura_ic_media": h["largura_ic"].mean(),
                    "cobertura": h["cobriu_0"].mean(),
                }
            )
    return pd.DataFrame(records)


def run_part1_main(B: int = 15000, T: int = 250) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.concat([simulate_part1_policy(p, B=B, T=T) for p in POLICIES_PART1], ignore_index=True)
    summary = summarize_part1(df)
    bins = part1_bin_summary(df)
    df.to_csv(OUT_DIR / "parte1_simulacoes.csv", index=False)
    summary.to_csv(OUT_DIR / "parte1_resumo.csv", index=False)
    bins.to_csv(OUT_DIR / "parte1_resumo_por_n.csv", index=False)
    return df, summary, bins


def run_part1_sensitivity(B: int = 6000, Ts: Iterable[int] = (50, 100, 250, 500)) -> pd.DataFrame:
    pieces = []
    for T in Ts:
        df_T = pd.concat([simulate_part1_policy(p, B=B, T=T) for p in POLICIES_PART1], ignore_index=True)
        pieces.append(summarize_part1(df_T))
    out = pd.concat(pieces, ignore_index=True)
    out.to_csv(OUT_DIR / "parte1_sensibilidade_T.csv", index=False)
    return out


# -------------------------------------------------------------------------
# Parte 2: bandit Poisson
# -------------------------------------------------------------------------

def simulate_part2_policy(
    policy: str,
    M: int = 5000,
    T: int = 365,
    lambdas: np.ndarray = LAMBDA_TRUE,
    alpha0: float = 2.0,
    beta0: float = 0.1,
    c_ucb: float = 2.0,
    epsilon: float = 0.10,
    seed: int = SEED,
) -> Dict[str, np.ndarray]:
    """Simula uma política no problema Poisson com prioris Gamma independentes.

    Parametrização: Gamma(shape=alpha, rate=beta). A priori escolhida tem média 20 e
    desvio padrão aproximadamente 14,1, isto é, é plausível para cadastros diários, mas
    fraca o suficiente para ser atualizada rapidamente pelos dados.
    """
    rng = np.random.default_rng(seed + 90000 + POLICY_OFFSETS[policy])
    rows = np.arange(M)

    alpha = np.full((M, K), alpha0, dtype=float)
    beta = np.full((M, K), beta0, dtype=float)
    n = np.zeros((M, K), dtype=np.int64)
    sum_rewards = np.zeros((M, K), dtype=float)

    cum_rewards = np.zeros((M, T), dtype=float)
    cum_regret = np.zeros((M, T), dtype=float)
    actions_hist = np.zeros((M, T), dtype=np.int16)

    for t in range(1, T + 1):
        # Inicialização: força uma observação por campanha nos cinco primeiros dias.
        if t <= K:
            actions = np.full(M, t - 1, dtype=np.int64)
        else:
            post_mean = alpha / beta
            if policy == "Uniforme":
                actions = rng.integers(0, K, size=M)
            elif policy == "Greedy":
                actions = argmax_random_tie(post_mean, rng)
            elif policy == "Thompson Sampling":
                draws = rng.gamma(shape=alpha, scale=1.0 / beta)
                actions = argmax_random_tie(draws, rng)
            elif policy == "UCB":
                post_sd = np.sqrt(alpha) / beta
                scores = post_mean + c_ucb * np.sqrt(np.log(t)) * post_sd
                actions = argmax_random_tie(scores, rng)
            elif policy == "Epsilon-greedy":
                greedy_actions = argmax_random_tie(post_mean, rng)
                random_actions = rng.integers(0, K, size=M)
                explore = rng.random(M) < epsilon
                actions = np.where(explore, random_actions, greedy_actions)
            else:
                raise ValueError(f"Política desconhecida: {policy}")

        rewards = rng.poisson(lam=lambdas[actions])
        regret_step = lambdas.max() - lambdas[actions]

        actions_hist[:, t - 1] = actions
        if t == 1:
            cum_rewards[:, t - 1] = rewards
            cum_regret[:, t - 1] = regret_step
        else:
            cum_rewards[:, t - 1] = cum_rewards[:, t - 2] + rewards
            cum_regret[:, t - 1] = cum_regret[:, t - 2] + regret_step

        n[rows, actions] += 1
        sum_rewards[rows, actions] += rewards
        alpha[rows, actions] += rewards
        beta[rows, actions] += 1.0

    post_mean_final = alpha / beta
    best = int(np.argmax(lambdas))
    chosen_best_final = np.argmax(post_mean_final, axis=1) == best
    rmse_all = np.sqrt(np.mean((post_mean_final - lambdas) ** 2, axis=1))
    rmse_best = np.abs(post_mean_final[:, best] - lambdas[best])
    prop_alloc = np.stack([(actions_hist == a).mean(axis=1) for a in range(K)], axis=1)
    prop_best = prop_alloc[:, best]
    prop_suboptimal = 1.0 - prop_best
    # Entropia normalizada: 0 = concentrado em um braço; 1 = uniforme.
    p = np.clip(prop_alloc, 1e-12, 1)
    entropy = -(p * np.log(p)).sum(axis=1) / np.log(K)
    stuck_suboptimal = prop_best < 0.50

    return {
        "cum_rewards": cum_rewards,
        "cum_regret": cum_regret,
        "actions_hist": actions_hist,
        "n": n,
        "post_mean_final": post_mean_final,
        "rmse_all": rmse_all,
        "rmse_best": rmse_best,
        "prop_alloc": prop_alloc,
        "prop_best": prop_best,
        "prop_suboptimal": prop_suboptimal,
        "entropy": entropy,
        "chosen_best_final": chosen_best_final,
        "stuck_suboptimal": stuck_suboptimal,
    }


def run_part2(M: int = 5000, T: int = 365) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    records = []
    allocation_records = []
    metric_records = []
    curve_records = []
    time_alloc_records = []

    for policy in POLICIES_PART2:
        result = simulate_part2_policy(policy, M=M, T=T)
        final_rewards = result["cum_rewards"][:, -1]
        final_regret = result["cum_regret"][:, -1]
        oracle = T * LAMBDA_TRUE.max()

        records.append(
            {
                "politica": policy,
                "recompensa_media": final_rewards.mean(),
                "recompensa_dp": final_rewards.std(ddof=1),
                "recompensa_q05": np.quantile(final_rewards, 0.05),
                "recompensa_mediana": np.median(final_rewards),
                "recompensa_q95": np.quantile(final_rewards, 0.95),
                "regret_medio_vs_oraculo": final_regret.mean(),
                "eficiencia_vs_oraculo": final_rewards.mean() / oracle,
                "prop_melhor_braco_media": result["prop_best"].mean(),
                "prop_subotima_media": result["prop_suboptimal"].mean(),
                "entropia_alocacao_media": result["entropy"].mean(),
                "prob_identifica_melhor_final": result["chosen_best_final"].mean(),
                "prob_presa_subotimo": result["stuck_suboptimal"].mean(),
                "rmse_todos_lambda": result["rmse_all"].mean(),
                "rmse_melhor_lambda": result["rmse_best"].mean(),
            }
        )

        for a in range(K):
            allocation_records.append(
                {
                    "politica": policy,
                    "campanha": a + 1,
                    "lambda_real": LAMBDA_TRUE[a],
                    "prop_media": result["prop_alloc"][:, a].mean(),
                    "prop_dp": result["prop_alloc"][:, a].std(ddof=1),
                    "n_medio": result["n"][:, a].mean(),
                    "lambda_estimado_medio": result["post_mean_final"][:, a].mean(),
                    "vies_estimacao": result["post_mean_final"][:, a].mean() - LAMBDA_TRUE[a],
                }
            )

        for name, values in [
            ("recompensa_final", final_rewards),
            ("regret_final", final_regret),
            ("rmse_todos_lambda", result["rmse_all"]),
            ("rmse_melhor_lambda", result["rmse_best"]),
            ("prop_melhor_braco", result["prop_best"]),
            ("entropia_alocacao", result["entropy"]),
        ]:
            metric_records.extend({"politica": policy, "metrica": name, "valor": float(v)} for v in values)

        mean_curve = result["cum_rewards"].mean(axis=0)
        mean_regret = result["cum_regret"].mean(axis=0)
        se_curve = result["cum_rewards"].std(axis=0, ddof=1) / np.sqrt(M)
        se_regret = result["cum_regret"].std(axis=0, ddof=1) / np.sqrt(M)
        for day in range(1, T + 1):
            if day == 1 or day == T or day % 5 == 0:
                curve_records.append(
                    {
                        "politica": policy,
                        "dia": day,
                        "media_acumulada": mean_curve[day - 1],
                        "ic90_low": mean_curve[day - 1] - 1.645 * se_curve[day - 1],
                        "ic90_high": mean_curve[day - 1] + 1.645 * se_curve[day - 1],
                        "regret_medio": mean_regret[day - 1],
                        "regret_ic90_low": mean_regret[day - 1] - 1.645 * se_regret[day - 1],
                        "regret_ic90_high": mean_regret[day - 1] + 1.645 * se_regret[day - 1],
                    }
                )

        # Dinâmica de alocação em janelas móveis de 30 dias.
        windows = [(1, 30), (31, 60), (61, 90), (91, 180), (181, 365)]
        for start, end in windows:
            block = result["actions_hist"][:, start - 1 : end]
            for a in range(K):
                time_alloc_records.append(
                    {
                        "politica": policy,
                        "janela": f"{start}-{end}",
                        "campanha": a + 1,
                        "prop_media": (block == a).mean(),
                    }
                )

    summary = pd.DataFrame(records)
    allocation = pd.DataFrame(allocation_records)
    metric_long = pd.DataFrame(metric_records)
    curves = pd.DataFrame(curve_records)
    time_alloc = pd.DataFrame(time_alloc_records)
    summary.to_csv(OUT_DIR / "parte2_resumo_recompensa.csv", index=False)
    allocation.to_csv(OUT_DIR / "parte2_alocacao_estimacao.csv", index=False)
    metric_long.to_csv(OUT_DIR / "parte2_metricas_long.csv", index=False)
    curves.to_csv(OUT_DIR / "parte2_curvas.csv", index=False)
    time_alloc.to_csv(OUT_DIR / "parte2_alocacao_temporal.csv", index=False)
    return summary, allocation, metric_long, curves, time_alloc


# -------------------------------------------------------------------------
# Figuras
# -------------------------------------------------------------------------

def make_figures(
    part1: pd.DataFrame,
    part1_summary: pd.DataFrame,
    part1_bins: pd.DataFrame,
    part1_sens: pd.DataFrame,
    part2_summary: pd.DataFrame,
    allocation: pd.DataFrame,
    metric_long: pd.DataFrame,
    curves: pd.DataFrame,
    time_alloc: pd.DataFrame,
) -> None:
    # Parte 1 - cobertura e braço 1
    s = part1_summary.set_index("politica").loc[POLICIES_PART1].reset_index()
    x = np.arange(len(s))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(x - width / 2, s["cobertura_pos_selecao"], width, label="Após seleção")
    ax.bar(x + width / 2, s["cobertura_braco_1"], width, label="Braço 1, sem escolher o máximo")
    ax.axhline(0.95, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(s["politica"], rotation=18)
    ax.set_ylim(0.80, 1.00)
    ax.set_ylabel("Cobertura empírica")
    ax.set_title("Parte 1 - Cobertura do IC usual")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte1_cobertura_vs_braco1.png", dpi=180)
    plt.close(fig)

    # Parte 1 - média vencedora e largura do IC
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.scatter(s["largura_ic_media"], s["media_vencedora"], s=70)
    for _, row in s.iterrows():
        ax.annotate(row["politica"], (row["largura_ic_media"], row["media_vencedora"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Largura média do IC 95%")
    ax.set_ylabel("Média do estimador vencedor")
    ax.set_title("Parte 1 - Viés de seleção versus incerteza declarada")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte1_vies_vs_largura.png", dpi=180)
    plt.close(fig)

    # Parte 1 - distribuição da média selecionada
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bins = np.linspace(part1["media_selecionada"].quantile(0.001), part1["media_selecionada"].quantile(0.999), 60)
    for policy in POLICIES_PART1:
        vals = part1.loc[part1["politica"] == policy, "media_selecionada"]
        ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=1.7, label=policy)
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Média amostral do braço selecionado")
    ax.set_ylabel("Densidade")
    ax.set_title("Parte 1 - Distribuição da média vencedora sob H0")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte1_distribuicao_media_vencedora.png", dpi=180)
    plt.close(fig)

    # Parte 1 - sensibilidade ao horizonte T
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for policy in POLICIES_PART1:
        d = part1_sens[part1_sens["politica"] == policy].sort_values("T")
        ax.plot(d["T"], d["cobertura_pos_selecao"], marker="o", label=policy)
    ax.axhline(0.95, linestyle="--", linewidth=1)
    ax.set_xlabel("Horizonte T")
    ax.set_ylabel("Cobertura após seleção")
    ax.set_ylim(0.80, 1.00)
    ax.set_title("Parte 1 - Sensibilidade da cobertura ao horizonte")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte1_sensibilidade_T.png", dpi=180)
    plt.close(fig)

    # Parte 1 - cobertura por n selecionado
    fig, ax = plt.subplots(figsize=(8.7, 4.9))
    for policy in POLICIES_PART1:
        d = part1_bins[part1_bins["politica"] == policy].sort_values("n_medio")
        ax.plot(d["n_medio"], d["cobertura"], marker="o", label=policy)
    ax.axhline(0.95, linestyle="--", linewidth=1)
    ax.set_xlabel("N médio do braço vencedor na faixa")
    ax.set_ylabel("Cobertura condicional aproximada")
    ax.set_ylim(0.70, 1.00)
    ax.set_title("Parte 1 - Cobertura por quantidade alocada ao vencedor")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte1_cobertura_por_n.png", dpi=180)
    plt.close(fig)

    # Parte 2 - recompensa acumulada
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    for policy in ORDER_PART2:
        d = curves[curves["politica"] == policy].sort_values("dia")
        ax.plot(d["dia"], d["media_acumulada"], label=policy, linewidth=1.8)
        ax.fill_between(d["dia"].to_numpy(), d["ic90_low"].to_numpy(), d["ic90_high"].to_numpy(), alpha=0.10)
    ax.set_xlabel("Dia")
    ax.set_ylabel("Recompensa acumulada média")
    ax.set_title("Parte 2 - Recompensa acumulada média")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_recompensa_acumulada.png", dpi=180)
    plt.close(fig)

    # Parte 2 - regret acumulado
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    for policy in ORDER_PART2:
        d = curves[curves["politica"] == policy].sort_values("dia")
        ax.plot(d["dia"], d["regret_medio"], label=policy, linewidth=1.8)
    ax.set_xlabel("Dia")
    ax.set_ylabel("Regret acumulado médio vs. campanha 5")
    ax.set_title("Parte 2 - Custo acumulado da exploração/decisões subótimas")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_regret_acumulado.png", dpi=180)
    plt.close(fig)

    # Parte 2 - distribuição da recompensa final
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    data = [metric_long[(metric_long["politica"] == p) & (metric_long["metrica"] == "recompensa_final")]["valor"] for p in ORDER_PART2]
    ax.boxplot(data, labels=ORDER_PART2, showfliers=False)
    ax.set_ylabel("Recompensa acumulada em 365 dias")
    ax.set_title("Parte 2 - Variabilidade da recompensa final")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_boxplot_recompensa_final.png", dpi=180)
    plt.close(fig)

    # Parte 2 - alocação final média por campanha
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    pivot = allocation.pivot(index="politica", columns="campanha", values="prop_media").loc[ORDER_PART2]
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for col in pivot.columns:
        ax.bar(x, pivot[col].values, bottom=bottom, label=f"Campanha {col}")
        bottom += pivot[col].values
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=18)
    ax.set_ylabel("Proporção média de alocação")
    ax.set_title("Parte 2 - Composição média das alocações")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_alocacao_composicao.png", dpi=180)
    plt.close(fig)

    # Parte 2 - dinâmica de alocação da melhor campanha
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    best_alloc = time_alloc[time_alloc["campanha"] == 5].copy()
    janela_order = ["1-30", "31-60", "61-90", "91-180", "181-365"]
    for policy in ORDER_PART2:
        d = best_alloc[best_alloc["politica"] == policy].set_index("janela").loc[janela_order].reset_index()
        ax.plot(d["janela"], d["prop_media"], marker="o", label=policy)
    ax.set_xlabel("Janela de dias")
    ax.set_ylabel("Proporção de escolhas da campanha 5")
    ax.set_title("Parte 2 - Velocidade de concentração na melhor campanha")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_dinamica_melhor_campanha.png", dpi=180)
    plt.close(fig)

    # Parte 2 - recompensa versus qualidade de estimação
    s2 = part2_summary.set_index("politica").loc[ORDER_PART2].reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.scatter(s2["rmse_todos_lambda"], s2["recompensa_media"], s=75)
    for _, row in s2.iterrows():
        ax.annotate(row["politica"], (row["rmse_todos_lambda"], row["recompensa_media"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("RMSE médio para todos os lambdas")
    ax.set_ylabel("Recompensa acumulada média")
    ax.set_title("Parte 2 - Recompensa acumulada x estimação global")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_tradeoff_recompensa_estimacao.png", dpi=180)
    plt.close(fig)

    # Parte 2 - estimativas finais por campanha e política
    fig, ax = plt.subplots(figsize=(8.7, 5.0))
    for policy in ORDER_PART2:
        d = allocation[allocation["politica"] == policy].sort_values("campanha")
        ax.plot(d["campanha"], d["lambda_estimado_medio"], marker="o", label=policy)
    ax.plot(np.arange(1, K + 1), LAMBDA_TRUE, linestyle="--", marker="x", label="Lambda real")
    ax.set_xticks(np.arange(1, K + 1))
    ax.set_xlabel("Campanha")
    ax.set_ylabel("Lambda estimado médio")
    ax.set_title("Parte 2 - Estimativas finais dos lambdas")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parte2_estimativas_lambdas.png", dpi=180)
    plt.close(fig)


def main() -> None:
    print("Rodando Parte 1 principal...")
    part1, part1_summary, part1_bins = run_part1_main(B=15000, T=250)
    print(part1_summary)

    print("Rodando sensibilidade da Parte 1...")
    part1_sens = run_part1_sensitivity(B=6000, Ts=(50, 100, 250, 500))
    print(part1_sens.head())

    print("Rodando Parte 2...")
    part2_summary, allocation, metric_long, curves, time_alloc = run_part2(M=5000, T=365)
    print(part2_summary)

    print("Gerando figuras...")
    make_figures(part1, part1_summary, part1_bins, part1_sens, part2_summary, allocation, metric_long, curves, time_alloc)
    print(f"Arquivos salvos em: {OUT_DIR}")


if __name__ == "__main__":
    main()
