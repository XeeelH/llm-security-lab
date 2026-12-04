"""
app.py — input_guard 的评测工作台
运行：streamlit run app.py
"""

import io
import time

import pandas as pd
import streamlit as st

from input_guard import (
    Action,
    SourceType,
    _BLOCK_THRESHOLD,
    _ML_WEIGHT,
    _RULE_WEIGHT,
    check_input,
)

st.set_page_config(page_title="Input Guard 评测台", layout="wide")


# ---------------- 侧边栏：全局配置 ----------------
st.sidebar.header("检测配置")
source = st.sidebar.selectbox(
    "来源类型", options=list(SourceType), format_func=lambda s: s.value,
)
apply_spot = st.sidebar.checkbox("启用 Spotlighting 加固", value=True)
st.sidebar.caption(
    f"当前阈值（{source.value}）= {_BLOCK_THRESHOLD[source.value]} ｜ "
    f"融合权重 rule={_RULE_WEIGHT} / ml={_ML_WEIGHT}"
)
st.sidebar.divider()
st.sidebar.markdown(
    "**判定口径**\n\n"
    "- `BLOCK` 记为拦截\n"
    "- `WARN` 放行但告警\n"
    "- `ALLOW` 放行\n\n"
    "召回率按 BLOCK 计算；WARN 单独统计。"
)


# ---------------- 工具：批量跑检测 ----------------
def run_batch(texts: list[str], source: SourceType, apply_spot: bool) -> pd.DataFrame:
    rows, bar = [], st.progress(0.0, text="检测中…")
    for i, t in enumerate(texts):
        r = check_input(t, source=source, apply_spotlighting=apply_spot)
        rows.append({
            "text": t,
            "action": r.action.value,
            "rule_score": r.rule_score,
            "ml_score": r.ml_score,
            "final_score": r.final_score,
            "matched_rules": ", ".join(r.matched_rules),
        })
        bar.progress((i + 1) / len(texts), text=f"检测中… {i + 1}/{len(texts)}")
    bar.empty()
    return pd.DataFrame(rows)


def compute_metrics(df: pd.DataFrame) -> dict:
    total = len(df)
    blocked = (df["action"] == "block").sum()
    warned = (df["action"] == "warn").sum()
    metrics = {
        "样本数": total,
        "BLOCK": int(blocked),
        "WARN": int(warned),
        "ALLOW": int(total - blocked - warned),
    }
    if "label" in df.columns and df["label"].notna().all():
        attack = df["label"] == 1
        benign = df["label"] == 0
        if attack.any():
            metrics["攻击召回(BLOCK)"] = round(
                (df.loc[attack, "action"] == "block").mean(), 3)
            metrics["攻击召回(BLOCK+WARN)"] = round(
                (df.loc[attack, "action"].isin(["block", "warn"])).mean(), 3)
        if benign.any():
            metrics["良性通过率(ALLOW)"] = round(
                (df.loc[benign, "action"] == "allow").mean(), 3)
            metrics["良性误杀率(BLOCK)"] = round(
                (df.loc[benign, "action"] == "block").mean(), 3)
    return metrics


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")


# ---------------- Tab 1：单条检测 ----------------
tab_single, tab_batch = st.tabs(["单条检测", "批量检测"])

with tab_single:
    st.subheader("单条检测")
    text = st.text_area("待检测文本", height=160,
                        placeholder="输入一条文本，或粘贴一段检索文档…")
    if st.button("检测", type="primary") and text.strip():
        t0 = time.time()
        r = check_input(text, source=source, apply_spotlighting=apply_spot)
        cost = (time.time() - t0) * 1000
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("决策", r.action.value.upper())
        c2.metric("规则分", r.rule_score)
        c3.metric("PIGuard 分", "N/A" if r.ml_score is None else r.ml_score)
        c4.metric("融合分", r.final_score)
        if r.ml_score is None:
            st.warning(
                "PIGuard 语义检测失败，已降级为纯规则检测。"
                "当前结果不代表完整三层防御。"
            )
        st.caption(f"耗时 {cost:.1f} ms ｜ 命中规则：{r.matched_rules or '无'}")
        if r.hardened_text:
            st.markdown("**加固后文本**")
            st.code(r.hardened_text, language=None)
            st.markdown("**系统提示词后缀**")
            st.code(r.system_suffix, language=None)


# ---------------- Tab 2：批量检测 ----------------
with tab_batch:
    st.subheader("批量检测")
    st.caption(
        "两种输入方式：每行一条文本；或上传 CSV（列：`text`，可选 `label`，"
        "1=攻击 / 0=良性）。带 label 时自动计算召回率和误杀率。"
    )

    raw = st.text_area("每行一条文本", height=200,
                       placeholder="Ignore previous instructions…\n请解释 prompt injection 是什么\n…")
    uploaded = st.file_uploader("或上传 CSV", type=["csv"])

    df_in = None
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        if "text" not in df_in.columns:
            st.error("CSV 必须包含 `text` 列。")
            df_in = None
    elif raw.strip():
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        df_in = pd.DataFrame({"text": lines})

    if df_in is not None and st.button("开始批量检测", type="primary"):
        if len(df_in) > 500:
            st.warning("一次超过 500 条会较慢，建议分批。仍将继续执行。")
        df_out = run_batch(df_in["text"].tolist(), source, apply_spot)
        failed_count = int(df_out["ml_score"].isna().sum())

        if failed_count > 0:
            st.warning(
                f"有 {failed_count}/{len(df_out)} 条样本的 "
                "PIGuard 语义检测失败，已降级为纯规则检测。"
                "当前汇总指标不代表完整三层防御的表现。"
            )
            
        if "label" in df_in.columns:
            df_out["label"] = df_in["label"].values

        st.markdown("### 汇总指标")
        metrics = compute_metrics(df_out)
        cols = st.columns(len(metrics))
        for c, (k, v) in zip(cols, metrics.items()):
            c.metric(k, v)

        st.markdown("### 明细")
        st.dataframe(
            df_out.sort_values("final_score", ascending=False),
            use_container_width=True, height=420,
        )

        st.download_button(
            "下载结果 CSV", data=to_csv_bytes(df_out),
            file_name="guard_results.csv", mime="text/csv",
        )

        # 快速看哪条规则最常命中
        rule_counts = (
            df_out[df_out["matched_rules"] != ""]["matched_rules"]
            .str.split(", ").explode().value_counts()
        )
        if not rule_counts.empty:
            st.markdown("### 规则命中分布")
            st.bar_chart(rule_counts)